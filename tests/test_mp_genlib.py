"""Unit tests for the multi-pipeline prompt composition / validation."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import mp_genlib as M  # noqa: E402


def test_ten_pipelines_vary_all_three_dimensions():
    assert len(M.PIPELINES) == 10
    models = {v[0] for v in M.PIPELINES.values()}
    temps = {v[1] for v in M.PIPELINES.values()}
    templates = {v[2] for v in M.PIPELINES.values()}
    assert len(models) >= 7          # several distinct models
    assert len(temps) >= 5           # several distinct temperatures
    assert templates == set(M.TEMPLATES)


def test_paired_prompt_embeds_source_and_is_deterministic():
    src = "Selective staining of DNA sequences using FISH allows detection [1]."
    p1 = M.compose_paired_prompt(src, "formal", 7)
    p2 = M.compose_paired_prompt(src, "formal", 7)
    assert p1 == p2                 # deterministic for a given index
    assert src in p1


def test_paired_prompt_differs_by_index():
    src = "A short human story opening about a lighthouse."
    assert M.compose_paired_prompt(src, "story", 1) != \
           M.compose_paired_prompt(src, "story", 2)


def test_paired_prompt_differs_by_template():
    """formal vs casual differ in wording/register even for the same source."""
    src = "A study of coral bleaching under thermal stress."
    formal = M.compose_paired_prompt(src, "formal", 3)
    casual = M.compose_paired_prompt(src, "casual", 3)
    assert formal != casual
    assert "academic" in formal or "abstract" in formal
    assert "casual" in casual or "friend" in casual or "chatty" in casual


def test_clean_output_strips_preamble_and_markdown():
    out = M.clean_output("Sure, " + "word " * 25)
    assert not out.lower().startswith("sure")
    assert "**" not in M.clean_output("**The end.**")


def test_is_valid_rejects_refusal_and_empty():
    ok, why = M.is_valid("", "formal")
    assert not ok and why == "empty"
    ok, why = M.is_valid("I'm sorry, I cannot help with that.", "formal")
    assert not ok and why == "refusal"


def test_is_valid_accepts_well_formed_text():
    text = "word " * 100 + "end."
    ok, why = M.is_valid(text.strip(), "formal")
    assert ok and why == "ok"


def test_keep_for_dataset_lenient_upper_bound():
    """Assembly keeps a text that overshoots the template's calibrated
    cap (genlib's strict is_valid would reject it) as long as it is under
    the global 700-word hard cap."""
    text = ("word " * 350 + "end.").strip()    # 351 words > story val_max=300
    ok, _ = M.keep_for_dataset(text, "story")
    assert ok  # lenient assembly rule keeps it (< 700 words)
    strict_ok, _ = M.is_valid(text, "story")
    assert not strict_ok  # but genlib's own strict validator would reject it


def test_keep_for_dataset_rejects_too_long_overall():
    text = ("word " * 800 + "end.").strip()
    ok, why = M.keep_for_dataset(text, "formal")
    assert not ok and why == "too_long"


def test_norm_collapses_case_and_whitespace():
    assert M.norm("  Hello   World\n") == "hello world"
