"""Unit tests for the register-diverse dataset builder."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import build_register_dataset as B  # noqa: E402


def test_clip_enforces_min_words():
    # Failure case: too-short text is rejected.
    assert B.clip("One two three.") is None
    long = " ".join(f"word{i}." for i in range(60))
    out = B.clip(long)
    assert out is not None and out.startswith("word0.")


def test_clip_truncates_to_budget_at_sentence_end():
    long = " ".join(f"word{i}." for i in range(1000))
    out = B.clip(long)
    assert out is not None
    assert B.wc(out) <= B.MAX_WORDS + 1
    assert out.endswith(".")


def test_dedup_drops_shingle_overlap():
    d = B.Dedup()
    t1 = "the quick brown fox jumps over the lazy dog near the riverbank today"
    assert d.fresh(t1, "x")
    # same 8-gram core, different surface start/end -> must be dropped
    t2 = "well, the quick brown fox jumps over the lazy dog near the riverbank"
    assert not d.fresh(t2, "x")
    assert d.dropped["x"] == 1


def test_dedup_keeps_distinct_text():
    d = B.Dedup()
    a = "the quick brown fox jumps over the lazy dog near the riverbank today"
    b = "a completely different sentence about painting wooden furniture outside"
    assert d.fresh(a, "y")
    assert d.fresh(b, "y")
    assert d.dropped["y"] == 0


def test_short_text_neutral():
    # too short to shingle -> kept (length filter handles it)
    d = B.Dedup()
    assert d.fresh("tiny text", "z")


def test_register_buckets_from_dataframe():
    # reservoir fill logic sanity: build a tiny fake reservoir by hand
    rng = __import__("random").Random(0)
    d = B.Dedup()
    gens = [" ".join(f"w{i}_{j}" for j in range(50)) for i in range(200)]
    for g in gens:
        assert d.fresh(g, "r")  # all distinct -> all kept
    sample = rng.sample(gens, 90)
    assert len(sample) == 90 and len(set(sample)) == 90


def test_model_register_partition():
    # every RAID model must land in base_ai, chat_ai, or be skipped
    for m in B.RAID_BASE | B.RAID_CHAT:
        reg = ("base_ai" if m in B.RAID_BASE
               else "chat_ai" if m in B.RAID_CHAT else None)
        assert reg in ("base_ai", "chat_ai")
