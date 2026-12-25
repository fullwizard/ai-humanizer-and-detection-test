"""Tests for the Gemini OOD eval helpers (assembler validation, fixed-FPR eval)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "evaluation"))

import numpy as np  # noqa: E402

import assemble_gemini_dataset as asm  # noqa: E402
from eval_gemini_ood import fixed_fpr_metrics  # noqa: E402
from harness import threshold_for_fpr  # noqa: E402


def test_shingles_overlap_detection():
    a = "the quick brown fox jumps over the lazy dog again"
    b = a + " extra tail"
    assert asm.shingles(a) & asm.shingles(b)   # overlapping text shares 8-grams
    c = "completely different words appear here in this new sentence text"
    assert not (asm.shingles(a) & asm.shingles(c))


def test_fpr_threshold_respects_cap():
    neg = np.array([0.0] * 98 + [0.5] * 1 + [0.99] * 1)
    thr = threshold_for_fpr(neg, 0.01)
    assert float((neg >= thr).mean()) <= 0.01
    # a mass of tied maximum negatives cannot be separated -> threshold above max
    tied = np.array([0.7, 0.7, 0.7, 0.7, 0.7])
    assert threshold_for_fpr(tied, 0.01) > 0.7


def test_fixed_fpr_metrics_realized_fpr_and_recall():
    rng = np.random.default_rng(0)
    human = rng.random(1000)
    ai = 0.5 + rng.random(500)  # shifted up
    m = fixed_fpr_metrics(human, ai)
    assert m["realized_fpr_100fpr"] <= 0.01 + 1e-9
    assert m["realized_fpr_500fpr"] <= 0.05 + 1e-9
    assert m["recall_500fpr"] > m["recall_100fpr"]
    assert m["recall_100fpr"] <= 1.0


def test_refusal_and_markdown_rejection_paths():
    import re
    assert asm.REFUSAL_RE.match("I'm sorry, I can't help with that.")
    assert asm.MARKDOWN_RE.search("## Heading\nBody text here")
    assert not asm.REFUSAL_RE.match("A normal sentence about potatoes.")
