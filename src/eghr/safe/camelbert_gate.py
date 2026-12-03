"""CAMeLBERT-DA contextual Arabic plausibility scorer for EGHR-V6.

Measures how strongly an Arabic token (or phrase) fits its surrounding Arabic
dialectal context under CAMeL-Lab/bert-base-arabic-camelbert-da (local cache,
CPU-friendly). Lower surprisal / higher contextual probability indicates the
token is functioning syntactically/semantically as native Arabic rather than an
out-of-language phonetically transliterated English code-switch.
"""
from functools import lru_cache
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer


def find_local_camelbert_snapshot() -> Path:
    hub_dir = Path.home() / ".cache/huggingface/hub/models--CAMeL-Lab--bert-base-arabic-camelbert-da/snapshots"
    snaps = sorted([p for p in hub_dir.iterdir() if p.is_dir()])
    if not snaps:
        raise FileNotFoundError(f"No cached CAMeLBERT-DA snapshot in {hub_dir}")
    # Prefer complete snapshots containing vocab.txt, config.json, and weights
    for s in reversed(snaps):
        if (s / "vocab.txt").exists() and (s / "config.json").exists() and (
            (s / "pytorch_model.bin").exists() or (s / "model.safetensors").exists()
        ):
            return s
    return snaps[0]


class CamelBertContextScorer:
    def __init__(self, device: str = "cpu", max_length: int = 128):
        self.snap = find_local_camelbert_snapshot()
        self.device = torch.device(device)
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.snap), local_files_only=True)
        self.model = AutoModelForMaskedLM.from_pretrained(str(self.snap), local_files_only=True).to(self.device)
        self.model.eval()
        self.mask_id = self.tokenizer.mask_token_id
        self.mask_token = self.tokenizer.mask_token

    @torch.inference_mode()
    def score_candidates(
        self,
        queries: Sequence[Tuple[List[str], int, int]],
        batch_size: int = 32,
    ) -> List[Dict[str, float]]:
        """Score a batch of `(tokens, start_idx, end_idx)` queries in one pass.

        For a single-token span, masks ONLY that token (replacing it with ONE
        `[MASK]` for the first subword, or N `[MASK]` matching subword count of the
        target word so CAMeLBERT scores the exact subword likelihood conditioned on
        surrounding left+right context).
        """
        results: List[Optional[Dict[str, float]]] = [None] * len(queries)
        prepared = []
        for q_idx, (tokens, start, end) in enumerate(queries):
            # Take +/- 20 tokens window around target span, masking identical repetitions so
            # ASR loops/repeats cannot leak fake rank=1 self-copy confidence.
            w_left = max(0, start - 20)
            w_right = min(len(tokens), end + 20)
            target_toks = tokens[start:end]
            target_set = set(target_toks)
            left_toks = [self.mask_token if t in target_set else t for t in tokens[w_left:start]]
            right_toks = [self.mask_token if t in target_set else t for t in tokens[end:w_right]]
            left_txt = " ".join(left_toks)
            target_txt = " ".join(target_toks)
            right_txt = " ".join(right_toks)

            target_ids = self.tokenizer.encode(target_txt, add_special_tokens=False)
            if not target_ids:
                results[q_idx] = {
                    "prob_first": 0.0, "prob_geom": 0.0, "surprisal": 30.0,
                    "surprisal_total": 30.0, "rank_first": 30000, "rank_max": 30000, "n_subwords": 0,
                }
                continue
            left_ids = self.tokenizer.encode(left_txt, add_special_tokens=False) if left_txt else []
            right_ids = self.tokenizer.encode(right_txt, add_special_tokens=False) if right_txt else []

            # Truncate symmetric edges if needed to stay within max_length - 2
            budget = self.max_length - 2 - len(target_ids)
            if len(left_ids) + len(right_ids) > budget:
                half = max(4, budget // 2)
                left_ids = left_ids[-half:]
                right_ids = right_ids[: max(0, budget - len(left_ids))]

            cls_id = self.tokenizer.cls_token_id
            sep_id = self.tokenizer.sep_token_id
            input_ids = [cls_id] + left_ids + [self.mask_id] * len(target_ids) + right_ids + [sep_id]
            mask_start = 1 + len(left_ids)
            prepared.append((q_idx, input_ids, mask_start, target_ids))

        for b_start in range(0, len(prepared), batch_size):
            batch = prepared[b_start : b_start + batch_size]
            max_len = max(len(x[1]) for x in batch)
            pad_id = self.tokenizer.pad_token_id or 0
            inp = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=self.device)
            attn = torch.zeros((len(batch), max_len), dtype=torch.long, device=self.device)
            for row_i, (_, ids, _, _) in enumerate(batch):
                inp[row_i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
                attn[row_i, : len(ids)] = 1

            logits = self.model(input_ids=inp, attention_mask=attn).logits
            for row_i, (q_idx, _, m_start, t_ids) in enumerate(batch):
                sub_probs = []
                ranks = []
                for off, tid in enumerate(t_ids):
                    lvec = logits[row_i, m_start + off]
                    probs = torch.softmax(lvec, dim=-1)
                    p = float(probs[tid].item())
                    sub_probs.append(max(p, 1e-12))
                    ranks.append(int((lvec > lvec[tid]).sum().item()) + 1)
                log_sum = sum(math.log(p) for p in sub_probs)
                log_geom = log_sum / len(sub_probs)
                prob_geom = math.exp(log_geom)
                surprisal = -log_geom / math.log(2.0)
                surprisal_total = -log_sum / math.log(2.0)
                results[q_idx] = {
                    "prob_first": sub_probs[0],
                    "prob_geom": prob_geom,
                    "surprisal": surprisal,
                    "surprisal_total": surprisal_total,
                    "rank_first": ranks[0],
                    "rank_max": max(ranks),
                    "n_subwords": len(t_ids),
                }

        return [r if r is not None else {} for r in results]
