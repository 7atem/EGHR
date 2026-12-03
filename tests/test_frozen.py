"""The engines and resources must stay byte-identical to the files frozen for the article."""
import hashlib
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "eghr"

# SHA-256 values recorded before held-out evaluation. The article cites the prefixes
# 84d5432c (engine) and ec0da35a (EGHR-Safe specification, frozen/V6_FROZEN_SPEC.json).
FROZEN = {
    "legacy/normalization_monolith.py": "84d5432c3385de5ae58561154fa285d7691e36aa6ed92f5c0f1178bd11c71a4a",
    "safe/eghr_v6.py": "85ac59bfe42f40f5d09fcb442df4571c14a00f825d72ef4e0e7cafb27c419636",
    "safe/camelbert_gate.py": "063ab3b8c2f8b4d63ba19d6cc81bfa09ec8f8ae1a5df28ae59cbb536d6a8f22c",
    "resources/ARABIC_MORPH_LEXICON.json": "fadb71eca0d6f95dd978ba3421c7dbed6c68af0bb31887d66c481ba58818a05e",
    "resources/kept_arabic_canon_minimum.json": "cf5053b24983e1629b0e8ed3fa6a9872a9fb7e77abb6681a4e8885572a1238e0",
}


@pytest.mark.parametrize("rel,expected", sorted(FROZEN.items()))
def test_frozen_file_unchanged(rel, expected):
    assert hashlib.sha256((SRC / rel).read_bytes()).hexdigest() == expected


def test_safe_spec_hash():
    spec = Path(__file__).resolve().parents[1] / "frozen" / "V6_FROZEN_SPEC.json"
    assert hashlib.sha256(spec.read_bytes()).hexdigest().startswith("ec0da35a")


def test_safe_spec_lists_same_engine():
    import json

    spec = json.loads((Path(__file__).resolve().parents[1] / "frozen" / "V6_FROZEN_SPEC.json").read_text())
    manifest = spec["sha256_manifest"]
    assert manifest["output/v6_dev_lab/src/eghr_v6.py"]["sha256"] == FROZEN["safe/eghr_v6.py"]
    assert manifest["output/v6_dev_lab/resources/ARABIC_MORPH_LEXICON.json"]["sha256"] == FROZEN["resources/ARABIC_MORPH_LEXICON.json"]
