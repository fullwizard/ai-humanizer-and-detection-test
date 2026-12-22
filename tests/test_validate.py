"""Unit tests for the validation / dedupe / balance code."""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import validate as V  # noqa: E402


def test_norm_collapses_case_and_whitespace():
    assert V.norm("  Hello   World\n") == "hello world"
    assert V.norm("A\tB") == "a b"


def test_dedupe_removes_normalised_duplicates():
    df = pd.DataFrame({"text": ["Hello world", "hello  WORLD", "Something else"]})
    out, dropped = V.dedupe(df)
    assert dropped == 1
    assert len(out) == 2
    assert out["text"].tolist() == ["Hello world", "Something else"]


def test_dedupe_keeps_distinct_texts():
    # Failure case: distinct texts must NOT be removed.
    df = pd.DataFrame({"text": ["alpha one", "beta two", "gamma three"]})
    out, dropped = V.dedupe(df)
    assert dropped == 0 and len(out) == 3


def test_balance_detects_even_and_uneven():
    even = pd.DataFrame({"type": [0, 0, 1, 1]})
    b = V.balance(even)
    assert b["balanced"] and b["delta"] == 0
    uneven = pd.DataFrame({"type": [0, 0, 0, 1]})
    b2 = V.balance(uneven)
    assert not b2["balanced"] and b2["delta"] == 2


GOOD = ("This is a perfectly ordinary sentence that comfortably exceeds the "
        "twenty word floor used by the validator and ends properly.")


def test_is_bad_flags_empty_refusal_truncated_and_keeps_good():
    assert V.is_bad("") == "empty"
    assert V.is_bad("Sure, here is your text " + GOOD) == "refusal"
    assert V.is_bad(" ".join(["word"] * 25)) == "truncated"
    assert V.is_bad(GOOD) is None


def test_drop_invalid_counts_reasons():
    df = pd.DataFrame({"text": [
        GOOD,
        "",
        "I'm sorry, I can't help with that.",
    ]})
    out, reasons = V.drop_invalid(df)
    assert len(out) == 1
    assert reasons == {"empty": 1, "refusal": 1}


def _write_inputs(tmp_path):
    human = pd.DataFrame({
        "text": ["Human one text about science.",
                 "Human two text about a story."],
        "type": [0, 0],
        "source": ["AIGTxt-abstract", "reddit-writingprompts"],
    })
    human.to_csv(tmp_path / "human.csv", index=False)
    raw = [
        # good sci
        {"id": "sci-0", "domain": "sci", "ok": True, "text": "Generated science text one here."},
        # good story
        {"id": "story-0", "domain": "story", "ok": True, "text": "Generated story text one here."},
        # duplicate of human -> must be dropped by global dedupe
        {"id": "sci-1", "domain": "sci", "ok": True, "text": "human one text about science."},
        # invalid -> ok False
        {"id": "story-1", "domain": "story", "ok": False, "text": ""},
    ]
    with open(tmp_path / "raw.jsonl", "w") as f:
        for r in raw:
            f.write(json.dumps(r) + "\n")


def test_build_caps_per_domain_and_dedupes_against_human(tmp_path):
    _write_inputs(tmp_path)
    df = V.build(str(tmp_path / "human.csv"), str(tmp_path / "raw.jsonl"),
                 str(tmp_path / "out.csv"), per_domain=1)
    # 2 human + 1 sci + 1 story = 4; the human-duplicate AI row is dropped.
    assert len(df) == 4
    assert V.balance(df)["balanced"]
    # the AI row that duplicated a human text must not be present as type 1
    ai_texts = df[df["type"] == 1]["text"].map(V.norm).tolist()
    assert V.norm("human one text about science.") not in ai_texts
    assert df["text"].map(V.norm).is_unique
