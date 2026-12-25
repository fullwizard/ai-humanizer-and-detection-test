"""Tests for the Phase-1 mirror-pair prompt/validation helpers."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import phase1_genlib as g


def test_compose_prompt_deterministic_and_contains_source():
    src = "Students today use technology constantly. " * 40
    p1 = g.compose_paired_prompt(src, "Is technology good?", "essay", 7)
    p2 = g.compose_paired_prompt(src, "Is technology good?", "essay", 7)
    assert p1 == p2  # deterministic given (domain, index)
    assert "Students today use technology constantly" in p1
    assert "Is technology good?" in p1
    assert "about" in p1 and "words" in p1  # length instruction present


def test_compose_prompt_varies_with_index():
    src = "A short casual post. " * 5
    prompts = {g.compose_paired_prompt(src, "", "casual", i) for i in range(8)}
    assert len(prompts) > 1  # randomized requirements actually vary


def test_request_length_clipped_to_domain_bounds():
    long = "word " * 3000
    prompt = g.compose_paired_prompt(long, "", "casual", 3)
    n = int([l for l in prompt.splitlines() if "about" in l][0].split("about ")[1].split(" ")[0])
    spec = g.DOMAINS["casual"]
    assert spec["prompt_min"] <= n <= spec["prompt_max"]


def test_clean_output_strips_preamble_and_markdown_but_keeps_paragraphs():
    raw = "Sure, here is a post:\n\n## Title\n\nPara one line.\n\nPara two line.\n\n**bold**"
    out = g.clean_output(raw)
    assert not out.lower().startswith("sure")
    assert "##" not in out and "**" not in out
    assert "\n\n" in out  # paragraph structure preserved


def test_is_valid_accepts_clean_mirror():
    text = ("Casual sentence one. Another sentence here. " * 30).strip()
    ok, why = g.is_valid(text, "casual")
    assert ok and why == "ok"


def test_is_valid_rejects_bad_output():
    assert g.is_valid("", "essay")[0] is False
    assert g.is_valid("I'm sorry, I cannot do that.", "essay")[1] == "refusal"
    assert g.is_valid("No final punctuation", "essay")[1] == "no_final_punctuation"
    assert g.is_valid("- bullet\n- list of things.", "essay")[1] == "markdown"
    short = "Too short. Really."
    assert g.is_valid(short, "essay")[1] == "too_short"
    long = "word " * 600 + "end."
    assert g.is_valid(long, "essay")[1] == "too_long"
