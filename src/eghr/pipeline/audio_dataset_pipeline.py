#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
audio_dataset_pipeline.py
A production-ready dataset pipeline with three modes (download, slice, transcribe),
now with extensive inline hints explaining design decisions and optimizations.

** PIPELINE CONFIGURATION & HINTS: **
- **Two-Pass ASR:** Uses two separate Hugging Face pipelines for Transcribe (Pass 1) and Translate (Pass 2).
- **Full Precision (FP32):** Both Pass 1 and Pass 2 use FP32 for maximum precision.
- **Auto-Checkpoint (NEW):** Transcription state is saved to out_jsonl every ~5 items. Resumes automatically on rerun.
- **VRAM Safety:** Batch size is aggressively set to 1 on CUDA to prevent resource-related hangs.
- **Output:** Consolidated into a single 'raw_dataset.jsonl' file and a '.stats.txt' report.
"""
# -------------------------------
# USAGE COMMANDS & HINTS (Updated)
# -------------------------------
"""
# 1. DOWNLOAD MODE (Requires FFmpeg)
#    Example: python3 -m eghr.cli.audio_dataset_pipeline download --urls_file video_urls.txt

# 2. SLICE MODE (Requires webrtcvad)
#    Example: python3 -m eghr.cli.audio_dataset_pipeline slice --in_glob "data/raw_audio/*.wav"

# 3. TRANSCRIBE MODE (Primary Workload - Highly Optimized)

#    -> Recommended (MAX STABILITY & AUTO-RESUME):
#       python3 -m eghr.cli.audio_dataset_pipeline transcribe \
#         --in_glob "data/audio_slices/*.wav" \
#         --out_jsonl "data/raw/raw_dataset.jsonl" \
#         --base_model "openai/whisper-large-v3" \
#         --batch_size 1 \
#         --add_translation true \
#         --transcription_word_details false \
#         --generate_report true

# (HINT: To force a fresh run, simply delete raw_dataset.jsonl before running the command.)
"""
import argparse
import os
import sys
import json
import math
import wave
import glob
import uuid
import shutil
import struct
import contextlib
import hashlib
import datetime
import warnings
from dataclasses import asdict, dataclass
from typing import List, Tuple, Iterable, Optional, Dict

# Third-party
import numpy as np

# Optional (for WER sanity check after transcription if desired)
try:
    import jiwer # noqa: F401
except Exception:
    jiwer = None

# -------------------------------
# Utility Functions
# -------------------------------

def ensure_dir(p: str):
    """HINT: Simple utility to create directories safely."""
    os.makedirs(p, exist_ok=True)

def read_lines(path: str) -> List[str]:
    """HINT: Reads file lines, stripping whitespace and ignoring empty lines."""
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]

def write_jsonl(path: str, rows: Iterable[dict]):
    """HINT: Writes a list of dictionaries to a JSONL file (one JSON object per line)."""
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def load_audio_mono16k(path: str) -> Tuple[np.ndarray, int]:
    """HINT: Standardizes audio to 16kHz, mono, float32 [-1,1]. This consistency is
       CRITICAL for both VAD and Whisper, which expects 16kHz input."""
    import soundfile as sf
    from scipy.signal import resample_poly

    audio, sr = sf.read(path, always_2d=False)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1) # Convert to mono by averaging channels
    if sr != 16000:
        # HINT: resample_poly is fast and high-quality for common rate conversions
        g = math.gcd(sr, 16000)
        up = 16000 // g
        down = sr // g
        audio = resample_poly(audio, up, down)
        sr = 16000
    # Guard against NaNs and ensure correct dtype
    audio = np.nan_to_num(audio).astype(np.float32)
    return audio, sr

def float_to_16bit_pcm(x: np.ndarray) -> bytes:
    """HINT: Converts float audio to 16-bit PCM bytes for use with webrtcvad."""
    x = np.clip(x, -1.0, 1.0)
    return (x * 32767.0).astype(np.int16).tobytes()

def save_wav16k(path: str, audio_f32: np.ndarray):
    """HINT: Saves the 16kHz float audio back as a standard 16-bit PCM WAV file."""
    ensure_dir(os.path.dirname(path))
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(float_to_16bit_pcm(audio_f32))

def parse_timecode(tc: Optional[str]) -> Optional[float]:
    """HINT: Robust parsing for timecodes (seconds or HH:MM:SS) for yt-dlp trimming."""
    if not tc:
        return None
    tc = str(tc).strip()
    if tc.isdigit():
        return float(tc)
    parts = tc.split(":")
    try:
        parts = [float(p) for p in parts]
    except ValueError:
        return None
    # Handles HH:MM:SS, MM:SS, or SS formats
    if len(parts) == 3:
        h, m, s = parts
        return h * 3600 + m * 60 + s
    if len(parts) == 2:
        m, s = parts
        return m * 60 + s
    if len(parts) == 1:
        return float(parts[0])
    return None

def download_audio(
    urls_file: str,
    out_dir: str = "data/raw_audio",
    start: Optional[str] = None,
    end: Optional[str] = None,
    audio_format: str = "wav",
    sample_rate: int = 16000,
    overwrite: bool = False,
):
    """HINT: Download mode uses yt-dlp and FFmpeg post-processing.
       FFmpeg is necessary for the format conversion and trimming."""
    import yt_dlp

    ensure_dir(out_dir)
    if shutil.which("ffmpeg") is None:
        print("[error] FFmpeg not found. Please install FFmpeg to use the download mode.")
        return

    # HINT: yt-dlp options are configured to:
    # 1. Get the best audio stream.
    # 2. Use FFmpeg to extract/convert it to the target format (WAV).
    # 3. Ensure 16kHz sample rate and mono channel (CRITICAL).
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(out_dir, "%(id)s.%(ext)s"),
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": audio_format,
            "preferredquality": "0",
        }],
        "postprocessor_args": [
            "-ar", str(sample_rate), "-ac", "1"
        ],
        "noplaylist": False,
        "ignoreerrors": True,
        "quiet": True,
        "restrictfilenames": True,
    }

    # HINT: Trimming logic uses -ss (start) and -t (duration) or -to (end) arguments
    # passed to FFmpeg via yt-dlp post-processor args.
    s_sec = parse_timecode(start)
    e_sec = parse_timecode(end)
    if s_sec is not None or e_sec is not None:
        if s_sec is not None:
            ydl_opts.setdefault("postprocessor_args", []).extend(["-ss", f"{s_sec}"])
        if e_sec is not None:
            if s_sec is not None:
                dur = max(0.0, e_sec - s_sec)
                ydl_opts.setdefault("postprocessor_args", []).extend(["-t", f"{dur}"])
            else:
                ydl_opts.setdefault("postprocessor_args", []).extend(["-to", f"{e_sec}"])

    urls = read_lines(urls_file)
    print(f"[download] {len(urls)} URL(s) -> {out_dir}")
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        for url in urls:
            for attempt in range(3): # HINT: Simple retry logic for transient network failures
                try:
                    info = ydl.extract_info(url, download=True)
                except Exception as e:
                    if attempt < 2:
                        print(f"[warn] {url}: {e} (retrying)")
                        continue
                    else:
                        print(f"[error] {url}: {e}")
                    break
                else:
                    if info is None:
                        print(f"[warn] Failed: {url}")
                    break

@dataclass
class VadConfig:
    """HINT: Configuration for the VAD slicing process."""
    profile: str = "legacy_webrtc_20s"
    frame_ms: int = 30               # frame length (ms) for VAD (10, 20, or 30 ms) - 30 is common for reliability
    aggressiveness: int = 2          # VAD aggressiveness 0-3 (3 = most aggressive) - 2 is a good balance
    min_speech_ms: int = 1500        # canonical retained-segment lower bound
    max_silence_ms: int = 0          # legacy WebRTC profile uses consecutive voiced runs
    min_gap_ms: int = 350            # merge padded runs if their gap is <= this value
    max_segment_ms: int = 20000      # canonical retained-segment upper bound
    pad_ms: int = 200                # padding on both sides of each voiced run

    @classmethod
    def legacy_webrtc_20s(cls) -> "VadConfig":
        """Return the configuration that generated the August 2025 corpus slices.

        The values and segmentation semantics reproduce the WebRTC fallback in
        ``dataset_pipeline_v1.py``/``dataset_pipeline_v2.py``.  Keeping this as
        a named profile prevents a nominal 20-second cap from being confused
        with the materially different modern segmentation algorithm.
        """
        return cls(
            profile="legacy_webrtc_20s",
            frame_ms=30,
            aggressiveness=2,
            min_speech_ms=1500,
            max_silence_ms=0,
            min_gap_ms=350,
            max_segment_ms=20000,
            pad_ms=200,
        )

    @classmethod
    def modern_30s(cls) -> "VadConfig":
        """Return the superseded November 2025 hard-cutting profile."""
        return cls(
            profile="modern_30s",
            frame_ms=30,
            aggressiveness=2,
            min_speech_ms=250,
            max_silence_ms=500,
            min_gap_ms=300,
            max_segment_ms=30000,
            pad_ms=100,
        )

def _frames_to_bytes(fr: np.ndarray) -> bytes:
    """HINT: Helper for VAD to convert float frame to 16-bit bytes."""
    return float_to_16bit_pcm(fr)

def _find_speech_segments_legacy_webrtc_20s(
    audio_16k: np.ndarray,
    cfg: VadConfig,
) -> List[Tuple[int, int]]:
    """Reproduce the WebRTC fallback used to create the August 2025 slices.

    The legacy implementation formed runs of consecutive voiced 30-ms frames,
    padded each run, and merged neighbouring runs only when both the padded gap
    and the resulting duration satisfied the configured limits.  It did not
    hard-cut long runs; the historical save gate discarded segments outside
    1.5--20.0 seconds.  These details are necessary for boundary compatibility.
    """
    import webrtcvad

    vad = webrtcvad.Vad(cfg.aggressiveness)
    frame_len = int(16000 * cfg.frame_ms / 1000)
    pcm = float_to_16bit_pcm(audio_16k)
    sample_width = 2
    frame_count = (len(pcm) // sample_width) // frame_len
    voiced_flags = []
    for frame_index in range(frame_count):
        start = frame_index * frame_len
        end = start + frame_len
        frame_bytes = pcm[start * sample_width:end * sample_width]
        try:
            voiced_flags.append(vad.is_speech(frame_bytes, 16000))
        except Exception:
            voiced_flags.append(False)

    pad_samples = int(cfg.pad_ms * 16)
    raw_segments: List[Tuple[int, int]] = []
    frame_index = 0
    while frame_index < len(voiced_flags):
        if not voiced_flags[frame_index]:
            frame_index += 1
            continue
        start = frame_index * frame_len
        while frame_index < len(voiced_flags) and voiced_flags[frame_index]:
            frame_index += 1
        end = frame_index * frame_len
        raw_segments.append(
            (max(0, start - pad_samples), min(len(audio_16k), end + pad_samples))
        )

    merged: List[Tuple[int, int]] = []
    current_start: Optional[int] = None
    current_end: Optional[int] = None
    for start, end in raw_segments:
        if current_start is None:
            current_start, current_end = start, end
            continue
        assert current_end is not None
        gap_seconds = (start - current_end) / 16000.0
        combined_seconds = (end - current_start) / 16000.0
        if (
            gap_seconds <= cfg.min_gap_ms / 1000.0
            and combined_seconds <= cfg.max_segment_ms / 1000.0
        ):
            current_end = end
        else:
            duration_ms = (current_end - current_start) * 1000.0 / 16000.0
            if cfg.min_speech_ms <= duration_ms <= cfg.max_segment_ms:
                merged.append((current_start, current_end))
            current_start, current_end = start, end
    if current_start is not None and current_end is not None:
        duration_ms = (current_end - current_start) * 1000.0 / 16000.0
        if cfg.min_speech_ms <= duration_ms <= cfg.max_segment_ms:
            merged.append((current_start, current_end))
    return merged


def _find_speech_segments_modern_30s(
    audio_16k: np.ndarray,
    cfg: VadConfig,
) -> List[Tuple[int, int]]:
    """The later 30-second splitter retained for historical replay."""
    import webrtcvad

    vad = webrtcvad.Vad(cfg.aggressiveness)
    frame_len = int(16000 * cfg.frame_ms / 1000)

    # Break audio into frames
    frames = [audio_16k[i:i+frame_len] for i in range(0, len(audio_16k), frame_len)]

    voiced_flags = []
    for i, fr in enumerate(frames):
        if len(fr) < frame_len:
            fr = np.pad(fr, (0, frame_len - len(fr)))  # pad last frame
        # HINT: webrtcvad expects 16-bit PCM bytes
        is_speech = vad.is_speech(_frames_to_bytes(fr), 16000)
        voiced_flags.append(is_speech)

    # Convert voiced flags to raw segments
    segments = []
    start_idx = None
    silence_run = 0
    for i, is_voiced in enumerate(voiced_flags):
        if is_voiced:
            if start_idx is None:
                start_idx = i
            silence_run = 0
        else:
            if start_idx is not None:
                silence_run += cfg.frame_ms
                # HINT: If silence exceeds max_silence_ms, the segment ends
                if silence_run >= cfg.max_silence_ms:
                    end_idx = i
                    segments.append((start_idx * frame_len, end_idx * frame_len))
                    start_idx = None
                    silence_run = 0
    if start_idx is not None: # Catch the last segment if it ends with speech
        segments.append((start_idx * frame_len, len(voiced_flags) * frame_len))

    # HINT: Merge segments that are close together (improves context for ASR)
    merged = []
    for (seg_start, seg_end) in segments:
        if not merged:
            merged.append([seg_start, seg_end])
        else:
            prev_start, prev_end = merged[-1]
            gap_ms = ((seg_start - prev_end) / 16000) * 1000.0
            if gap_ms <= cfg.min_gap_ms:
                # Merge: Extend the end of the previous segment
                merged[-1][1] = seg_end
            else:
                merged.append([seg_start, seg_end])

    # Apply padding and split long segments
    final_segments = []
    for (seg_start, seg_end) in merged:
        # HINT: Apply padding using sample indices (16 samples per ms)
        beg = max(0, seg_start - int(cfg.pad_ms * 16))
        end = min(len(audio_16k), seg_end + int(cfg.pad_ms * 16))

        if (end - beg) < int(16000 * cfg.min_speech_ms / 1000):
            continue  # skip very short segments

        # HINT: Split logic ensures no segment is too long for Whisper's memory limits
        max_len_samples = int(16000 * cfg.max_segment_ms / 1000)
        cur = beg
        while cur < end:
            seg_end_cut = min(end, cur + max_len_samples)
            final_segments.append((cur, seg_end_cut))
            cur = seg_end_cut

    return final_segments


def find_speech_segments(audio_16k: np.ndarray, cfg: VadConfig) -> List[Tuple[int, int]]:
    """Dispatch to a named, reproducible WebRTC segmentation profile."""
    if cfg.profile == "legacy_webrtc_20s":
        return _find_speech_segments_legacy_webrtc_20s(audio_16k, cfg)
    if cfg.profile == "modern_30s":
        return _find_speech_segments_modern_30s(audio_16k, cfg)
    raise ValueError(f"Unknown VAD profile: {cfg.profile!r}")


def _source_windows(
    sample_count: int,
    cycle_seconds: Optional[Tuple[int, ...]],
    sample_rate: int = 16000,
) -> List[Tuple[int, int]]:
    """Return deterministic source-file windows for legacy pipeline replay.

    The August 2025 corpus builder presented WebRTC VAD with alternating
    20-minute and 10-minute media files.  VAD state and edge padding therefore
    reset at every media-file boundary.  Applying the same VAD configuration to
    one long WAV is not equivalent.  ``cycle_seconds=(1200, 600)`` recreates
    those source-file boundaries without writing redundant intermediate WAVs.
    """
    if sample_count < 0:
        raise ValueError("sample_count must be non-negative")
    if not cycle_seconds:
        return [(0, sample_count)] if sample_count else []
    if any(not isinstance(value, int) or value <= 0 for value in cycle_seconds):
        raise ValueError("source-window durations must be positive integers")

    windows: List[Tuple[int, int]] = []
    start = 0
    window_index = 0
    while start < sample_count:
        duration_samples = cycle_seconds[window_index % len(cycle_seconds)] * sample_rate
        end = min(sample_count, start + duration_samples)
        windows.append((start, end))
        start = end
        window_index += 1
    return windows


def _parse_source_window_cycle(value: Optional[str]) -> Optional[Tuple[int, ...]]:
    """Parse a comma-separated source-window cycle such as ``1200,600``."""
    if value is None or not value.strip():
        return None
    try:
        cycle = tuple(int(part.strip()) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "source-window cycle must contain integer seconds, e.g. 1200,600"
        ) from exc
    if not cycle or any(value <= 0 for value in cycle):
        raise argparse.ArgumentTypeError("source-window durations must be positive")
    return cycle

def slice_folder(
    in_glob: str = "data/raw_audio/*.wav",
    out_dir: str = "data/audio_slices",
    cfg: VadConfig = VadConfig(),
    start_index: int = 0,
    manifest_path: str = "data/slices_manifest.jsonl",
    source_window_cycle_s: Optional[Tuple[int, ...]] = None,
) -> List[str]:
    """HINT: Orchestrates the VAD slicing process and creates a manifest with crucial metadata (like SHA-1)."""
    from tqdm import tqdm

    ensure_dir(out_dir)
    files = sorted(glob.glob(in_glob))
    print(f"[slice] {len(files)} file(s) from {in_glob}")

    out_paths = []
    manifest_entries = []
    counter = start_index

    for f in tqdm(files, desc="VAD"):
        audio, _ = load_audio_mono16k(f)
        source_segment_index = 0
        for source_window_index, (window_start, window_end) in enumerate(
            _source_windows(len(audio), source_window_cycle_s)
        ):
            window_audio = audio[window_start:window_end]
            segments = find_speech_segments(window_audio, cfg)
            for segment_index_in_window, (local_start, local_end) in enumerate(segments):
                start = window_start + local_start
                end = window_start + local_end
                seg_audio = audio[start:end]
                out_path = os.path.join(out_dir, f"audio_{counter:05d}.wav")
                save_wav16k(out_path, seg_audio)
                out_paths.append(out_path)

                # Create manifest entry for this segment.
                entry = {
                    "audio_filepath": out_path,
                    "orig_audio_filepath": f,
                    "orig_start_sec": round(start / 16000, 3),
                    "orig_end_sec": round(end / 16000, 3),
                    "duration": round((end - start) / 16000, 3),
                    "audio_sha1": None, # Will be filled next
                    "vad_profile": cfg.profile,
                    "source_window_cycle_s": list(source_window_cycle_s or []),
                    "source_window_index": source_window_index,
                    "source_window_start_sec": round(window_start / 16000, 3),
                    "source_window_end_sec": round(window_end / 16000, 3),
                    "segment_index_in_window": segment_index_in_window,
                    "source_segment_index": source_segment_index,
                }
                manifest_entries.append(entry)
                source_segment_index += 1
                counter += 1

    print(f"[slice] wrote {len(out_paths)} segments -> {out_dir}")

    # Compute SHA-1 for each segment and write manifest
    if manifest_path:
        # HINT: Hashing is critical for deduplication and verifying file integrity
        for entry in tqdm(manifest_entries, desc="Hashing"):
            try:
                with open(entry["audio_filepath"], "rb") as segf:
                    data = segf.read()
                entry["audio_sha1"] = hashlib.sha1(data).hexdigest()
            except Exception as e:
                print(f"[warn] Could not hash {entry['audio_filepath']}: {e}")

        write_jsonl(manifest_path, manifest_entries)
        print(f"[slice] manifest saved to {manifest_path}")

        manifest_hash = hashlib.sha256()
        with open(manifest_path, "rb") as manifest_file:
            for block in iter(lambda: manifest_file.read(1024 * 1024), b""):
                manifest_hash.update(block)
        metadata = {
            "schema_version": 1,
            "vad_profile": cfg.profile,
            "vad_config": asdict(cfg),
            "source_window_cycle_s": list(source_window_cycle_s or []),
            "input_glob": in_glob,
            "input_files": files,
            "segment_count": len(manifest_entries),
            "manifest_sha256": manifest_hash.hexdigest(),
        }
        metadata_path = manifest_path + ".meta.json"
        with open(metadata_path, "w", encoding="utf-8") as metadata_file:
            json.dump(metadata, metadata_file, ensure_ascii=False, indent=2)
            metadata_file.write("\n")
        print(f"[slice] metadata saved to {metadata_path}")

    return out_paths

def _len_s(path):
    """HINT: Helper to safely get audio duration using the wave module."""
    try:
        with contextlib.closing(wave.open(path, "rb")) as wf:
            return wf.getnframes() / float(wf.getframerate())
    except Exception as e:
        print(f"[warn] Could not read duration for {path}: {e}")
        return 0.0


def _decode_complete(row: dict, text_key: str, completion_key: str) -> bool:
    """Distinguish a valid empty decoder output from an unprocessed field."""
    if row.get(completion_key) is True:
        return True
    value = row.get(text_key)
    return isinstance(value, str) and bool(value.strip())


def _upgrade_checkpoint_row(
    row: dict,
    *,
    checkpoint_was_finalized: bool,
    add_translation: bool,
) -> dict:
    """Upgrade older checkpoints to explicit per-task completion semantics.

    Historical checkpoints used ``empty_transcript`` as a rejection marker and
    did not distinguish an empty translated string from work that had not run.
    A finalized checkpoint proves that Pass 2 visited every non-rejected row;
    the exception is a legacy empty-transcript row, which Pass 2 skipped and
    must therefore be scheduled for translation on resume.
    """
    legacy_reason = row.get("reason")
    legacy_empty_raw = legacy_reason == "empty_transcript"
    if legacy_empty_raw:
        row.pop("reason", None)
        row["raw_transcript"] = str(row.get("raw_transcript") or "")
        row["raw_decode_complete"] = True
        row["raw_transcript_empty"] = True
    elif legacy_reason in {"pass1_error", "pass2_error"}:
        row[f"legacy_{legacy_reason}"] = True
        row.pop("reason", None)

    if _decode_complete(row, "raw_transcript", "raw_decode_complete"):
        row["raw_decode_complete"] = True
        row["raw_transcript_empty"] = not bool(
            str(row.get("raw_transcript") or "").strip()
        )
    else:
        row.setdefault("raw_decode_complete", False)

    if add_translation:
        translation_complete = _decode_complete(
            row, "english_translation", "translation_decode_complete"
        )
        if checkpoint_was_finalized and not legacy_empty_raw and row.get("reason") is None:
            translation_complete = isinstance(row.get("english_translation"), str)
        row["translation_decode_complete"] = translation_complete
        if translation_complete:
            row["english_translation_empty"] = not bool(
                str(row.get("english_translation") or "").strip()
            )
    return row

def write_stats_report(path: str, stats: dict, meta: dict):
    """Generates a comprehensive summary report from transcription statistics."""
    with open(path, "w", encoding="utf-8") as f:
        f.write("##################################################\n")
        f.write("## DATASET PIPELINE TRANSCRIPTION SUMMARY REPORT ##\n")
        f.write("##################################################\n\n")

        # --- Runtime Summary ---
        f.write("## 1. Pipeline Performance ##\n")
        f.write(f"Total Runtime: {meta.get('total_runtime_h', 0.0):.3f} hours\n")
        f.write(f"Processing Speed: {stats.get('accepted_duration_s', 0.0) / meta.get('total_runtime_seconds', 1e-6):.2f}x Real Time (RT)\n")
        f.write("\n")

        # --- Statistics Summary ---
        f.write("## 2. Dataset Statistics ##\n")
        f.write(f"Total Clips Processed: {stats.get('total_clips', 0)}\n")
        f.write(f"Clips Accepted:        {stats.get('accepted_clips', 0)}\n")
        f.write(f"Clips Rejected:        {stats.get('rejected_clips', 0)}\n")
        f.write(f"Clips Incomplete:      {stats.get('incomplete_clips', 0)}\n")
        f.write(f"Empty Raw Outputs:     {stats.get('empty_raw_outputs', 0)}\n")
        f.write(f"Empty Translation Outputs: {stats.get('empty_translation_outputs', 0)}\n")
        f.write(f"Total Duration (h):    {stats.get('total_duration_h', 0.0):.3f} hours\n")
        f.write(f"Accepted Duration (h): {stats.get('accepted_duration_h', 0.0):.3f} hours\n")
        f.write(f"Total Transcribed Words: {stats.get('total_word_count', 0)}\n")
        f.write(f"Average Words/Second (WPS): {stats.get('avg_wps', 0.0):.2f}\n")
        f.write("\n")

        f.write("## 3. Rejection Breakdown ##\n")
        # Ensure all reasons are covered, including 'duration_out_of_bounds'
        sorted_reasons = sorted(stats.get('rejection_reasons', {}).items(), key=lambda item: item[1], reverse=True)
        for reason, count in sorted_reasons:
            f.write(f"- {reason:<25}: {count}\n")
        f.write("\n")

        # --- Configuration/Metadata ---
        f.write("## 4. Configuration & Model Metadata ##\n")
        f.write(f"Model Used: {meta.get('base_model', 'N/A')}\n")
        f.write(f"Model Revision: {meta.get('model_revision', 'N/A')}\n")
        f.write(f"Device: {meta.get('device', 'N/A')}\n")
        f.write(f"Beam Size / Temp: {meta.get('beam_size', 'N/A')} / {meta.get('temperature', 'N/A')}\n")
        f.write(f"Pass 1 Dtype/Batch Size: {meta.get('dtype_pass1', 'N/A')} / {meta.get('batch_size_pass1', 'N/A')}\n")
        f.write(f"Pass 2 Dtype/Batch Size: {meta.get('dtype_pass2', 'N/A')} / {meta.get('batch_size_pass2', 'N/A')}\n")
        f.write(f"Word Details Enabled: {meta.get('transcription_word_details_enabled', 'N/A')}\n")
        f.write(f"Translation Enabled: {meta.get('translation_enabled', 'N/A')}\n")
        f.write(f"Min/Max Duration Filter: {meta.get('min_duration_s', 'N/A')}s / {meta.get('max_duration_s', 'N/A')}s\n")
        f.write(f"Generation Date: {meta.get('datetime', 'N/A')}\n")
        f.write("##################################################\n")
    print(f"[report] Summary report saved to {path}")

# --- NEW: Checkpointing Transcribe Function ---
def transcribe_folder(
    in_glob: str = "data/audio_slices/*.wav",
    out_jsonl: str = "data/raw/raw_dataset.jsonl",
    base_model: str = "openai/whisper-large-v3",
    model_revision: Optional[str] = None,
    device: Optional[str] = None,
    batch_size: int = 4,
    beam_size: int = 10,
    temperature: float = 0.0,
    max_new_tokens: int = 380,
    add_translation: bool = True,
    translation_word_details: bool = False,
    transcription_word_details: bool = True,  # word details for transcription only
    demo_mode: bool = False,
    min_duration_s: float = 0.5,
    max_duration_s: float = 45.0,
    generate_report: bool = True,
):
    """
    Core transcription function with automatic checkpoint resume.

    Checkpoint semantics:
    - `out_jsonl` is used as a checkpoint.
    - Explicit per-task completion flags distinguish valid empty output from pending work.
    - Translation is decoded independently of whether transcription is empty.
    - Duration exclusions are final; task errors remain resumable.
    - To force a a fresh run, delete `out_jsonl` before calling this.
    """
    import datetime
    import glob
    import json
    import os
    import warnings

    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline
    from tqdm import tqdm

    start_time = datetime.datetime.now()

    # --- Suppress HF noise ---
    warnings.filterwarnings(
        "ignore",
        message="`return_token_timestamps` is deprecated for WhisperFeatureExtractor",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message="Token-level timestamps may not be reliable for task 'translate'",
        category=UserWarning,
    )

    # ---------------------------------------------------------
    # 0) Discover files (with demo mode)
    # ---------------------------------------------------------
    files = sorted(glob.glob(in_glob))
    if demo_mode:
        # HINT: Demo mode uses a larger default limit of 10 for a meaningful test
        files = files[:10]
        print(f"[INFO] DEMO MODE ENABLED: {len(files)} file(s) from glob.")
    else:
        print(f"[INFO] FULL MODE: {len(files)} file(s) from glob.")

    if not files:
        print(f"[transcribe] no files matched: {in_glob}")
        # Emit an empty report for bookkeeping
        end_time = datetime.datetime.now()
        total_runtime_s = (end_time - start_time).total_seconds()
        meta_info = {
            "base_model": base_model,
            "model_revision": model_revision,
            "device": device,
            "beam_size": beam_size,
            "temperature": temperature,
            "batch_size_pass1": 0,
            "batch_size_pass2": 0,
            "datetime": end_time.strftime("%Y-%m-%dT%H:%M:%S"),
            "dtype_pass1": "float32",
            "dtype_pass2": "float32",
            "transcription_word_details_enabled": transcription_word_details,
            "translation_enabled": add_translation,
            "demo_mode": demo_mode,
            "min_duration_s": min_duration_s,
            "max_duration_s": max_duration_s,
            "total_runtime_seconds": round(total_runtime_s, 2),
            "total_runtime_h": round(total_runtime_s / 3600.0, 3),
        }
        if generate_report:
            stats = {
                "total_clips": 0,
                "accepted_clips": 0,
                "rejected_clips": 0,
                "total_duration_h": 0.0,
                "accepted_duration_h": 0.0,
                "total_duration_s": 0.0,
                "accepted_duration_s": 0.0,
                "total_word_count": 0,
                "avg_wps": 0.0,
                "rejection_reasons": {},
            }
            write_stats_report(out_jsonl + ".stats.txt", stats, meta_info)
        return

    # ---------------------------------------------------------
    # 1) Load checkpoint (if out_jsonl already exists)
    # ---------------------------------------------------------
    existing_rows: List[dict] = []
    checkpoint_was_finalized = os.path.isfile(out_jsonl + ".meta")
    if os.path.exists(out_jsonl):
        try:
            with open(out_jsonl, "r", encoding="utf-8") as f_ckpt:
                for ln in f_ckpt:
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        existing_rows.append(json.loads(ln))
                    except Exception:
                        # Skip malformed lines and continue
                        continue
            print(f"[resume] Loaded checkpoint with {len(existing_rows)} row(s) from {out_jsonl}")
        except Exception as e:
            print(f"[warn] Failed to load checkpoint {out_jsonl}: {e}")
            existing_rows = []

    existing_by_path: Dict[str, dict] = {}
    for r in existing_rows:
        p = r.get("audio_filepath")
        if isinstance(p, str):
            existing_by_path[p] = r

    # ---------------------------------------------------------
    # 2) Build master row list and apply duration filtering
    # ---------------------------------------------------------
    all_rows: List[dict] = []
    for p in files:
        row = existing_by_path.get(p)
        if row is not None:
            row = _upgrade_checkpoint_row(
                row,
                checkpoint_was_finalized=checkpoint_was_finalized,
                add_translation=add_translation,
            )
            # Ensure all required keys exist
            if "duration" not in row or not isinstance(row["duration"], (int, float)):
                row["duration"] = round(_len_s(p), 3)
            row.setdefault("raw_transcript", None)
            if transcription_word_details:
                row.setdefault("transcription_word_details", None)
            if add_translation:
                row.setdefault("english_translation", None)
            all_rows.append(row)
        else:
            d = _len_s(p)
            r = {
                "audio_filepath": p,
                "duration": round(d, 3),
                "raw_transcript": None,
                "english_translation": None if add_translation else None,
                "raw_decode_complete": False,
                "translation_decode_complete": False,
            }
            if transcription_word_details:
                r["transcription_word_details"] = None
            # Duration filter
            if not (min_duration_s <= d <= max_duration_s):
                r["reason"] = "duration_out_of_bounds"
            all_rows.append(r)

    # Index for quick lookup
    row_by_path: Dict[str, dict] = {r["audio_filepath"]: r for r in all_rows}

    def _is_rejected(r: dict) -> bool:
        return r.get("reason") == "duration_out_of_bounds"

    # Pending work sets (Initial calculation for logging)
    # Only transcribe if the task has not completed. Empty text can be a valid
    # completed decoder result and must not be confused with ``None``.
    paths_to_transcribe = [
        r["audio_filepath"]
        for r in all_rows
        if not _is_rejected(r)
        and not _decode_complete(r, "raw_transcript", "raw_decode_complete")
    ]

    paths_to_translate: List[str] = []
    if add_translation:
        # Translation is an independent task view; an empty raw transcript does
        # not prevent the translation decoder from supplying candidates.
        paths_to_translate = [
            r["audio_filepath"]
            for r in all_rows
            if not _is_rejected(r)
               and not _decode_complete(
                   r, "english_translation", "translation_decode_complete"
               )
        ]

    print(f"[info] Pending: {len(paths_to_transcribe)} to transcribe, "
          f"{len(paths_to_translate)} to translate.")

    # If nothing left to do, just recompute meta+report and exit
    if not paths_to_transcribe and (not add_translation or not paths_to_translate):
        print("[resume] All files already processed. Nothing to do.")
        end_time = datetime.datetime.now()
        _finalize_and_report(
            all_rows,
            out_jsonl,
            base_model,
            model_revision,
            device,
            beam_size,
            temperature,
            batch_size_pass1=0,
            batch_size_pass2=0,
            transcription_word_details=transcription_word_details,
            add_translation=add_translation,
            demo_mode=demo_mode,
            min_duration_s=min_duration_s,
            max_duration_s=max_duration_s,
            start_time=start_time,
            end_time=end_time,
            generate_report=generate_report,
        )
        return

    # ---------------------------------------------------------
    # 3) Device / dtype / batch-size (FP32 safety policy)
    # ---------------------------------------------------------
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    dtype_pass1 = torch.float32
    dtype_pass2 = torch.float32

    batch_size_safe = 1
    batch_size_pass1 = batch_size_safe
    batch_size_pass2 = batch_size_safe

    if device == "cpu" and batch_size > 1:
        print(f"[info] Requested batch_size={batch_size} overridden to {batch_size_safe} for CPU.")
    elif device.startswith("cuda"):
        if batch_size > batch_size_safe:
            print(f"[warn] Requested batch_size={batch_size} overridden to 1 for VRAM safety (FP32).")

    print(f"[info] Effective Batch Sizes: Pass 1={batch_size_pass1}, Pass 2={batch_size_pass2}")

    # ---------------------------------------------------------
    # 4) PASS 1: TRANSCRIPTION (only pending clips)
    # ---------------------------------------------------------
    if paths_to_transcribe:
        print(f"[info] Starting Pass 1 (Transcription) on {len(paths_to_transcribe)} file(s)...")

        processor1 = WhisperProcessor.from_pretrained(base_model, revision=model_revision)
        model1 = WhisperForConditionalGeneration.from_pretrained(
            base_model, revision=model_revision, torch_dtype=dtype_pass1
        )
        model1.to(device)

        asr1 = pipeline(
            "automatic-speech-recognition",
            model=model1,
            tokenizer=processor1.tokenizer,
            feature_extractor=processor1.feature_extractor,
            device=device,
            chunk_length_s=None,
        )

        gen_kwargs_transcribe = {
            "task": "transcribe",
            "num_beams": int(beam_size),
            "temperature": float(temperature),
            "max_new_tokens": int(max_new_tokens),
        }

        ckpt_interval = 5
        processed_since_ckpt = 0

        # HINT: Loop over paths to ensure checkpointing is granular
        for path in tqdm(paths_to_transcribe, desc="Pass 1: Transcribe (FP32)"):
            try:
                # Execute pipeline for single file (batch_size=1 equivalent)
                out = asr1(
                    path,
                    generate_kwargs=gen_kwargs_transcribe,
                    return_timestamps=("word" if transcription_word_details else False),
                )
            except Exception as e:
                print(f"\n[error] Pass 1 failed for {path}: {e}")
                r = row_by_path[path]
                r["pass1_error"] = str(e)
                # Save immediately after an error
                write_jsonl(out_jsonl, all_rows)
                processed_since_ckpt = 0
                continue

            r = row_by_path[path]
            r["raw_transcript"] = out.get("text", "") or ""
            r["raw_decode_complete"] = True
            r["raw_transcript_empty"] = not bool(r["raw_transcript"].strip())
            r.pop("pass1_error", None)

            if transcription_word_details:
                wd = out.get("chunks") or out.get("words") or None
                if isinstance(wd, list) and wd and isinstance(wd[0], dict):
                    r["transcription_word_details"] = [
                        {
                            "word": (w.get("word") or w.get("text") or "").strip(),
                            "start": float(w.get("timestamp", (None, None))[0])
                                    if isinstance(w.get("timestamp"), tuple)
                                    else float(w.get("start", 0.0) or 0.0),
                            "end": float(w.get("timestamp", (None, None))[1])
                                  if isinstance(w.get("timestamp"), tuple)
                                  else float(w.get("end", 0.0) or 0.0),
                        }
                        for w in wd
                        if (w.get("word") or w.get("text"))
                    ]
                else:
                    r["transcription_word_details"] = None

            processed_since_ckpt += 1
            if processed_since_ckpt >= ckpt_interval:
                write_jsonl(out_jsonl, all_rows)
                processed_since_ckpt = 0

        # Final checkpoint after Pass 1
        write_jsonl(out_jsonl, all_rows)
        print("[info] Cleaning up Pass 1 resources...")
        del model1, asr1, processor1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---------------------------------------------------------
    # 5) PASS 2: TRANSLATION (only pending clips)
    # ---------------------------------------------------------
    # PATCH APPLIED: Recompute paths_to_translate to include newly transcribed clips
    if add_translation:
        paths_to_translate = [
            r["audio_filepath"]
            for r in all_rows
            if not _is_rejected(r)
               and not _decode_complete(
                   r, "english_translation", "translation_decode_complete"
               )
        ]
    else:
        paths_to_translate = []

    if add_translation and paths_to_translate:
        print(f"[info] Starting Pass 2 (Translation) on {len(paths_to_translate)} file(s)...")

        processor2 = WhisperProcessor.from_pretrained(base_model, revision=model_revision)
        model2 = WhisperForConditionalGeneration.from_pretrained(
            base_model, revision=model_revision, torch_dtype=dtype_pass2
        )
        model2.to(device)

        asr2 = pipeline(
            "automatic-speech-recognition",
            model=model2,
            tokenizer=processor2.tokenizer,
            feature_extractor=processor2.feature_extractor,
            device=device,
            chunk_length_s=None,
        )

        gen_kwargs_translate = {
            "task": "translate",
            "num_beams": int(beam_size),
            "temperature": float(temperature),
            "max_new_tokens": int(max_new_tokens),
        }

        ckpt_interval = 5
        processed_since_ckpt = 0

        for path in tqdm(paths_to_translate, desc="Pass 2: Translate (FP32)"):
            try:
                # Execute pipeline for single file (batch_size=1 equivalent)
                out_tr = asr2(
                    path,
                    generate_kwargs=gen_kwargs_translate,
                    return_timestamps=False,
                )
            except Exception as e:
                print(f"\n[error] Pass 2 failed for {path}: {e}")
                r = row_by_path[path]
                r["pass2_error"] = str(e)
                # Save immediately after an error
                write_jsonl(out_jsonl, all_rows)
                processed_since_ckpt = 0
                continue

            r = row_by_path[path]
            r["english_translation"] = out_tr.get("text", "") or ""
            r["translation_decode_complete"] = True
            r["english_translation_empty"] = not bool(
                r["english_translation"].strip()
            )
            r.pop("pass2_error", None)

            processed_since_ckpt += 1
            if processed_since_ckpt >= ckpt_interval:
                write_jsonl(out_jsonl, all_rows)
                processed_since_ckpt = 0

        # Final checkpoint after Pass 2
        write_jsonl(out_jsonl, all_rows)
        print("[info] Cleaning up Pass 2 resources...")
        del model2, asr2, processor2
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        if add_translation:
            print("[info] No clips need translation. Skipping Pass 2.")


    # ---------------------------------------------------------
    # 6) Final stats + meta + report
    # ---------------------------------------------------------
    end_time = datetime.datetime.now()
    _finalize_and_report(
        all_rows,
        out_jsonl,
        base_model,
        model_revision,
        device,
        beam_size,
        temperature,
        batch_size_pass1=batch_size_pass1,
        batch_size_pass2=batch_size_pass2,
        transcription_word_details=transcription_word_details,
        add_translation=add_translation,
        demo_mode=demo_mode,
        min_duration_s=min_duration_s,
        max_duration_s=max_duration_s,
        start_time=start_time,
        end_time=end_time,
        generate_report=generate_report,
    )


def _finalize_and_report(
    all_rows: List[dict],
    out_jsonl: str,
    base_model: str,
    model_revision: Optional[str],
    device: Optional[str],
    beam_size: int,
    temperature: float,
    batch_size_pass1: int,
    batch_size_pass2: int,
    transcription_word_details: bool,
    add_translation: bool,
    demo_mode: bool,
    min_duration_s: float,
    max_duration_s: float,
    start_time,
    end_time,
    generate_report: bool,
):
    """Shared tail used both when we actually do work and when resume finds everything already done."""
    import json

    total_runtime_s = (end_time - start_time).total_seconds()

    meta_info = {
        "base_model": base_model,
        "model_revision": model_revision,
        "device": device,
        "beam_size": beam_size,
        "temperature": temperature,
        "batch_size_pass1": batch_size_pass1,
        "batch_size_pass2": batch_size_pass2,
        "datetime": end_time.strftime("%Y-%m-%dT%H:%M:%S"),
        "dtype_pass1": "float32",
        "dtype_pass2": "float32",
        "transcription_word_details_enabled": transcription_word_details,
        "translation_enabled": add_translation,
        "demo_mode": demo_mode,
        "min_duration_s": min_duration_s,
        "max_duration_s": max_duration_s,
        "total_runtime_seconds": round(total_runtime_s, 2),
        "total_runtime_h": round(total_runtime_s / 3600.0, 3),
    }

    # Final snapshot of JSONL
    write_jsonl(out_jsonl, all_rows)
    print(f"[transcribe] wrote all results to: {out_jsonl}")

    meta_path = out_jsonl + ".meta"
    try:
        with open(meta_path, "w", encoding="utf-8") as f_meta:
            json.dump(meta_info, f_meta, ensure_ascii=False, indent=2)
        print(f"[transcribe] wrote metadata to {meta_path}")
    except Exception as e:
        print(f"[warn] Failed to write metadata file {meta_path}: {e}")

    if not generate_report:
        return

    # Aggregate stats from final rows
    stats = {
        "total_clips": 0,
        "accepted_clips": 0,
        "rejected_clips": 0,
        "incomplete_clips": 0,
        "empty_raw_outputs": 0,
        "empty_translation_outputs": 0,
        "total_duration_s": 0.0,
        "accepted_duration_s": 0.0,
        "total_word_count": 0,
        "rejection_reasons": {},
    }

    for r in all_rows:
        stats["total_clips"] += 1
        d = float(r.get("duration", 0.0) or 0.0)
        stats["total_duration_s"] += d

        reason = r.get("reason")
        txt = (r.get("raw_transcript") or "").strip()

        if reason:
            stats["rejected_clips"] += 1
            stats["rejection_reasons"][reason] = stats["rejection_reasons"].get(reason, 0) + 1
        else:
            raw_complete = _decode_complete(
                r, "raw_transcript", "raw_decode_complete"
            )
            translation_complete = (
                not add_translation
                or _decode_complete(
                    r, "english_translation", "translation_decode_complete"
                )
            )
            if not raw_complete or not translation_complete:
                stats["incomplete_clips"] += 1
            else:
                stats["accepted_clips"] += 1
                stats["accepted_duration_s"] += d
                stats["total_word_count"] += len(txt.split())
                stats["empty_raw_outputs"] += int(not bool(txt))
                if add_translation:
                    stats["empty_translation_outputs"] += int(
                        not bool((r.get("english_translation") or "").strip())
                    )

    stats["total_duration_h"] = stats["total_duration_s"] / 3600.0
    stats["accepted_duration_h"] = stats["accepted_duration_s"] / 3600.0
    stats["avg_wps"] = (
        stats["total_word_count"] / stats["accepted_duration_s"]
        if stats["accepted_duration_s"] > 0 else 0.0
    )

    report_path = out_jsonl + ".stats.txt"
    write_stats_report(report_path, stats, meta_info)


def main():
    """HINT: Main function handles CLI argument parsing and calling the correct mode."""
    ap = argparse.ArgumentParser(description="Dataset pipeline (download, slice, transcribe)")
    sub = ap.add_subparsers(dest="mode", required=True)

    # download mode arguments
    ap_dl = sub.add_parser("download", help="Fetch audio with yt-dlp")
    ap_dl.add_argument("--urls_file", default="video_urls.txt")
    ap_dl.add_argument("--out_dir", default="data/raw_audio")
    ap_dl.add_argument("--start", default=None, help="Optional global start time (ss or HH:MM:SS)")
    ap_dl.add_argument("--end", default=None, help="Optional global end time (ss or HH:MM:SS)")
    ap_dl.add_argument("--audio_format", default="wav")
    ap_dl.add_argument("--sample_rate", type=int, default=16000)
    ap_dl.add_argument("--overwrite", action="store_true")

    # slice mode arguments
    ap_sl = sub.add_parser("slice", help="VAD segmentation (webrtcvad)")
    ap_sl.add_argument("--in_glob", default="data/raw_audio/*.wav")
    ap_sl.add_argument("--out_dir", default="data/audio_slices")
    ap_sl.add_argument(
        "--vad_profile",
        choices=["modern_30s", "legacy_webrtc_20s"],
        default="legacy_webrtc_20s",
        help=(
            "Named segmentation semantics. legacy_webrtc_20s exactly overrides "
            "the individual VAD arguments with the August 2025 corpus settings."
        ),
    )
    ap_sl.add_argument("--frame_ms", type=int, default=30, choices=[10, 20, 30])
    ap_sl.add_argument("--aggressiveness", type=int, default=2, choices=[0, 1, 2, 3])
    ap_sl.add_argument("--min_speech_ms", type=int, default=250)
    ap_sl.add_argument("--max_silence_ms", type=int, default=500)
    ap_sl.add_argument("--min_gap_ms", type=int, default=300)
    ap_sl.add_argument("--max_segment_ms", type=int, default=30000)
    ap_sl.add_argument("--pad_ms", type=int, default=100)
    ap_sl.add_argument("--start_index", type=int, default=0)
    ap_sl.add_argument(
        "--source_window_cycle_s",
        type=_parse_source_window_cycle,
        default=None,
        help=(
            "Optional comma-separated source-file boundary cycle in seconds. "
            "Use 1200,600 to replay the historical 20-minute/10-minute input split."
        ),
    )
    ap_sl.add_argument("--manifest", default="data/slices_manifest.jsonl",
                       help="Output manifest file with segment info (SHA-1, timings).")

    # transcribe mode arguments
    ap_tr = sub.add_parser("transcribe", help="Transcribe slices with Whisper (HF)")
    ap_tr.add_argument("--in_glob", default="data/audio_slices/*.wav")
    ap_tr.add_argument("--out_jsonl", default="data/raw/raw_dataset.jsonl")
    ap_tr.add_argument("--base_model", default="openai/whisper-large-v3")
    ap_tr.add_argument(
        "--model_revision",
        default=None,
        help="Optional immutable Hugging Face model revision/commit.",
    )
    ap_tr.add_argument("--device", default=None)
    # MODIFIED: Default batch size for CLI is 1 for max stability
    ap_tr.add_argument("--batch_size", type=int, default=1)
    ap_tr.add_argument("--beam_size", type=int, default=10)
    ap_tr.add_argument("--temperature", type=float, default=0.0)
    ap_tr.add_argument("--max_new_tokens", type=int, default=380)
    # HINT: Use type=lambda to robustly parse "true"/"false" from the command line
    ap_tr.add_argument("--add_translation", type=lambda x: str(x).lower() in {"1", "true", "yes"}, default=True)
    ap_tr.add_argument("--translation_word_details", type=lambda x: str(x).lower() in {"1", "true", "yes"}, default=False,
                        help="Deprecated: Retains CLI signature but logic is removed. Use --transcription_word_details.")
    # HINT: This is the updated, controlling flag.
    ap_tr.add_argument("--transcription_word_details", type=lambda x: str(x).lower() in {"1", "true", "yes"}, default=False,
                        help="Enable word-level timestamps and details for the raw transcription. If False, the key is omitted.")
    ap_tr.add_argument("--demo_mode", type=lambda x: str(x).lower() in {"1", "true", "yes"}, default=False,
                        help="If true, processes only a small subset of files found by in_glob for testing.")
    ap_tr.add_argument("--min_duration_s", type=float, default=0.5)
    ap_tr.add_argument("--max_duration_s", type=float, default=45.0)
    # NEW: Report generation is now TRUE by default
    ap_tr.add_argument("--generate_report", type=lambda x: str(x).lower() in {"1", "true", "yes"}, default=True,
                        help="If true (default), automatically generates a .stats.txt summary report.")

    args = ap.parse_args()

    # HINT: Ensure all boolean flags are cast to Python booleans before passing
    if args.mode == "download":
        download_audio(
            urls_file=args.urls_file,
            out_dir=args.out_dir,
            start=args.start,
            end=args.end,
            audio_format=args.audio_format,
            sample_rate=args.sample_rate,
            overwrite=args.overwrite,
        )
    elif args.mode == "slice":
        if args.vad_profile == "legacy_webrtc_20s":
            cfg = VadConfig.legacy_webrtc_20s()
        else:
            cfg = VadConfig(
                profile=args.vad_profile,
                frame_ms=args.frame_ms,
                aggressiveness=args.aggressiveness,
                min_speech_ms=args.min_speech_ms,
                max_silence_ms=args.max_silence_ms,
                min_gap_ms=args.min_gap_ms,
                max_segment_ms=args.max_segment_ms,
                pad_ms=args.pad_ms,
            )
        slice_folder(
            in_glob=args.in_glob,
            out_dir=args.out_dir,
            cfg=cfg,
            start_index=args.start_index,
            manifest_path=args.manifest,
            source_window_cycle_s=args.source_window_cycle_s,
        )
    elif args.mode == "transcribe":
        transcribe_folder(
            in_glob=args.in_glob,
            out_jsonl=args.out_jsonl,
            base_model=args.base_model,
            model_revision=args.model_revision,
            device=args.device,
            batch_size=args.batch_size,
            beam_size=args.beam_size,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            add_translation=bool(args.add_translation),
            translation_word_details=bool(args.translation_word_details),
            transcription_word_details=bool(args.transcription_word_details),
            demo_mode=bool(args.demo_mode),
            min_duration_s=args.min_duration_s,
            max_duration_s=args.max_duration_s,
            generate_report=bool(args.generate_report), # Pass the new flag
        )
    else:
        raise SystemExit("Unknown mode")

if __name__ == "__main__":
    main()
