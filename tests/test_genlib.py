"""Unit tests for prompt composition (paired generation)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import genlib  # noqa: E402


def test_paired_prompt_embeds_source_and_is_deterministic():
    src = "Selective staining of DNA sequences using FISH allows detection [1]."
    p1 = genlib.compose_paired_prompt(src, "sci", 7)
    p2 = genlib.compose_paired_prompt(src, "sci", 7)
    assert p1 == p2                       # deterministic for a given index
    assert src in p1                      # the human text is embedded
    assert "same research" in p1
    assert "words" in p1


def test_paired_prompt_differs_by_index():
    src = "A short human story opening about a lighthouse."
    assert genlib.compose_paired_prompt(src, "story", 1) != \
           genlib.compose_paired_prompt(src, "story", 2)


def test_clean_output_strips_preamble_and_markdown():
    out = genlib.clean_output("Sure, " + "word " * 25)
    assert not out.lower().startswith("sure")
    assert "**" not in genlib.clean_output("**The end.**")


def test_is_valid_rejects_refusal_and_accepts_good():
    good = " ".join(["This is a valid abstract sentence"] * 8) + "."
    ok, _ = genlib.is_valid(good, "sci")
    assert ok
    bad, why = genlib.is_valid("I'm sorry, I can't help with that request.", "sci")
    assert not bad and why == "refusal"
