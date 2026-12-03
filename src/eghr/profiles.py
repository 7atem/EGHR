"""The two maintained EGHR profiles. Historical curated rules cannot be enabled."""
from pathlib import Path
THRESHOLDS = dict(min_accept_single=0.80, min_accept_span=0.78,
    weighted_coverage_floor=0.40, normal_runner_up_margin=0.06,
    prefix_peel_stripped_min_for_delta=0.92, fusion_synergy_margin=0.02)
PROFILES = ("canonical", "lean")
def make_config(profile="canonical", *, kept_arabic_path=None):
    if profile not in PROFILES:
        raise ValueError(f"Unknown EGHR profile: {profile}")
    from eghr.legacy import normalization_monolith as m
    path = Path(kept_arabic_path) if kept_arabic_path else Path(__file__).resolve().parents[2]/"config/kept_arabic_canon_minimum.json"
    if not path.is_file():
        raise FileNotFoundError(f"Provide the kept-Arabic safeguard resource: {path}")
    lean = profile == "lean"
    m.set_mechanism_switches(strict_no_compound_span=lean)
    return m.NormalizerConfig(kept_arabic_path=str(path),
        kept_arabic_set=m.load_kept_arabic_set_from_file(str(path)),
        enable_phonetic_overrides=False, enable_peeling=True,
        enable_fusion=not lean, max_span_length=1 if lean else 3,
        enable_postpass_rescue=not lean, enable_long_distance_rescue=not lean,
        enable_gap_salvage=not lean, enable_context_aware_kept_arabic=True,
        enable_context_aware_en_rescue=True, **THRESHOLDS)
