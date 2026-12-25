"""Tests for the OOD family-holdout round (family map + holdout build logic)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "research"))
from family_map import family  # noqa: E402


def test_family_map_core_assignments():
    assert family("glm-4.6") == "glm"
    assert family("kimi-k3") == "moonshot"
    assert family("deepseek-4.1-flash") == "deepseek"
    assert family("gpt-4o") == "gpt"
    assert family("chatgpt") == "gpt"
    assert family("TT_gpt2_xl") == "gpt"
    assert family("claude-sonnet-5") == "claude"
    assert family("qwen-3.8-max") == "qwen"
    assert family("minimax-m3") == "minimax"
    assert family("nemotron-3-ultra") == "nvidia"


def test_family_map_separate_families():
    # the three holdout families must not collapse into gpt or each other
    fams = {family(m) for m in ["glm-4.6", "kimi-k3", "deepseek-4.1-flash",
                                "gpt-4o", "chatgpt", "gpt2"]}
    assert fams == {"glm", "moonshot", "deepseek", "gpt"}


def test_family_map_raw_router_ids():
    assert family("[FW] GLM 5.3 Flash - Fireworks") == "glm"
    assert family("[FW] Kimi K3 - Fireworks") == "moonshot"
    assert family("[FW] DeepSeek 4.1 Flash - Fireworks") == "deepseek"


def test_holdout_build_drops_only_target_family(tmp_path, monkeypatch):
    tb = pd.DataFrame({
        "text": ["a", "b", "c", "d", "e", "f"],
        "type": [1, 1, 1, 0, 0, 1],
        "source": ["s"] * 6,
        "model": ["glm-4.6", "kimi-k3", "gpt2", "human", "human", "glm-4.6"],
        "register": ["x"] * 6,
    })
    tb["family"] = tb["model"].map(family)
    drop = (tb["type"] == 1) & (tb["family"] == "glm")
    kept = tb[~drop]
    assert len(kept) == 4
    assert (kept["type"] == 0).sum() == 2          # human side untouched
    assert "glm-4.6" not in kept["model"].values   # all glm AI rows gone
    assert (kept["model"] == "kimi-k3").sum() == 1  # other families kept


@pytest.mark.parametrize("fam,dropped", [("glm", 332), ("moonshot", 328),
                                         ("deepseek", 321)])
def test_built_holdout_csvs_match_manifest(fam, dropped):
    man = __import__("json").loads(
        (REPO / "data" / "ood" / "manifest.json").read_text())
    h = man["holdouts"][fam]
    assert h["dropped_ai_rows"] == dropped
    assert h["train_rows"] == man["train_b_rows"] - dropped
    assert h["human"] == 15530                     # human side unchanged
    csv = pd.read_csv(REPO / "data" / "pools_train" / f"train_b_minus_{fam}.csv")
    assert len(csv) == h["train_rows"]
