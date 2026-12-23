"""Tests for the multi-family humanizer pipeline: rewrite validation + assembly."""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import build_humanized as B  # noqa: E402
import humanize as H  # noqa: E402


GOOD = ("Health care generates a lot of administrative data, and much of it is "
        "hard to capture and exchange in useful ways for the people who rely on "
        "it every single day.")


def test_is_valid_humanized_accepts_good_text():
    ok, why = H.is_valid_humanized(GOOD)
    assert ok and why == "ok"


def test_is_valid_humanized_rejects_failure_cases():
    assert H.is_valid_humanized("") == (False, "empty")
    assert H.is_valid_humanized("I'm sorry, I can't help with that.")[1] == "refusal"
    assert H.is_valid_humanized(" ".join(["word"] * 30))[1] == "truncated"
    assert H.is_valid_humanized("too short.")[1] == "too_short"
    # a rewrite that drifts into another script must be rejected
    assert H.is_valid_humanized("这是一段中文文本。" * 5)[1] == "non_english"


def test_load_valid_keeps_last_ok_and_skips_failures(tmp_path):
    p = tmp_path / "raw.jsonl"
    recs = [
        {"id": "a", "ok": False, "humanized": ""},
        {"id": "a", "ok": True, "humanized": "first", "original": "x"},
        {"id": "a", "ok": True, "humanized": "second", "original": "x"},
        {"id": "b", "ok": True, "humanized": "only", "original": "y"},
    ]
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    out = B.load_valid(str(p))
    assert out["a"]["humanized"] == "second"   # last valid wins
    assert out["b"]["humanized"] == "only"
    assert list(out.keys()) == ["a", "b"]       # first-seen id order


def _write_inputs(tmp_path):
    human = pd.DataFrame({
        "text": ["Human abstract one about FISH.", "Human story one."],
        "type": [0, 0],
        "source": ["AIGTxt-abstract", "reddit-writingprompts"],
        "model": ["human", "human"],
        "domain": ["sci", "story"],
    })
    human.to_csv(tmp_path / "dataset.csv", index=False)
    raw = [
        {"id": "ai-0", "ok": True, "source": "claude-sonnet-5-sci",
         "model": "claude-sonnet-5", "domain": "sci",
         "original": "AI abstract.", "humanized": "Rewritten abstract here."},
        {"id": "ai-1", "ok": True, "source": "gpt-4o-story",
         "model": "gpt-4o", "domain": "story",
         "original": "AI story.", "humanized": "Rewritten story here."},
        # duplicate of a human text -> must be dropped by global dedupe
        {"id": "ai-2", "ok": True, "source": "claude-sonnet-5-sci",
         "model": "claude-sonnet-5", "domain": "sci",
         "original": "AI abstract.", "humanized": "human abstract one about fish."},
        # invalid -> ok False, skipped
        {"id": "ai-3", "ok": False, "source": "gpt-4o-story",
         "model": "gpt-4o", "domain": "story", "humanized": ""},
    ]
    (tmp_path / "raw.jsonl").write_text(
        "\n".join(json.dumps(r) for r in raw) + "\n")


def test_build_tags_sources_by_model_and_dedupes(tmp_path):
    _write_inputs(tmp_path)
    df = B.build(str(tmp_path / "dataset.csv"), str(tmp_path / "raw.jsonl"),
                 str(tmp_path / "out.csv"))
    # 2 human + 2 valid unique humanized (the human-duplicate is dropped)
    assert len(df) == 4
    assert list(df.columns) == ["text", "type", "source", "model", "domain"]
    assert df["type"].value_counts().to_dict() == {0: 2, 1: 2}
    assert df["text"].map(H.genlib.norm).is_unique
    ai = df[df["type"] == 1]
    # source = humanized-<model>, model preserved, domain preserved
    assert set(ai["source"]) == {"humanized-claude-sonnet-5", "humanized-gpt-4o"}
    assert set(ai["model"]) == {"claude-sonnet-5", "gpt-4o"}
    assert set(ai["domain"]) == {"sci", "story"}
