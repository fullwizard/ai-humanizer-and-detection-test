"""Tests for scripts/build_pools_train.py helpers and eval_pools length bins."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from build_pools_train import REGISTERS, Dedup, norm, shingles  # noqa: E402
from eval_pools import length_bin  # noqa: E402


def test_shingles_deterministic_and_normalized():
    assert shingles("Hello,  world! Hello world foo bar baz qux") == \
        shingles("hello world hello world foo bar baz qux")
    # short text has no shingles
    assert shingles("too short") == set()


def test_dedup_drops_overlapping_text():
    d = Dedup()
    t = "the quick brown fox jumps over the lazy dog again and again"
    assert d.fresh(t, "x")
    assert not d.fresh(t, "x")
    assert d.dropped["x"] == 1
    # near-identical with punctuation/case differences still collides
    assert not d.fresh(t.upper().replace(",", ""), "x")


def test_stratified_pools_sample_spans_all_registers():
    from build_pools_train import stratified_pools_sample
    fresh = pd.DataFrame({
        "text": [f"{r} passage {i} " + " ".join(f"w{j}" for j in range(50))
                 for r in REGISTERS for i in range(10)],
        "register": [r for r in REGISTERS for _ in range(10)],
    })
    out = stratified_pools_sample(fresh, 12, 20221231)
    assert set(out["register"]) == set(REGISTERS)  # all 6 registers present
    assert (out["type"] == 0).all()


def test_stratified_pools_sample_failure_case_insufficient_pool():
    """Asks for more per-register rows than exist: silently caps, never errors,
    and never returns rows from a missing register."""
    from build_pools_train import stratified_pools_sample
    fresh = pd.DataFrame({
        "text": [" ".join(f"w{j}" for j in range(50)) for _ in range(3)],
        "register": ["literary"] * 3,
    })
    out = stratified_pools_sample(fresh, 60, 20221231)
    assert len(out) == 3  # capped at what exists
    assert set(out["register"]) == {"literary"}


def test_length_bin_boundaries():
    assert length_bin(199) == "<200"
    assert length_bin(200) == "200-400"
    assert length_bin(400) == "200-400"
    assert length_bin(401) == ">400"


def test_train_csvs_exist_and_match_manifest():
    man_p = REPO / "data" / "pools_train" / "manifest.json"
    if not man_p.exists():
        pytest.skip("training sets not built yet")
    import json
    man = json.loads(man_p.read_text())
    for name, meta in man["sets"].items():
        p = REPO / "data" / "pools_train" / f"{name}.csv"
        assert p.exists(), name
        df = pd.read_csv(p)
        assert len(df) == meta["rows"], name
        assert set(df["type"].unique()) <= {0, 1}
