"""Tests for the pools ingestion shared utilities (scripts/pools/common.py)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "pools"))

from common import (DedupIndex, clean_text, looks_english, shingles,
                    split_passages, strip_html, wc)


def test_shingles_are_stable_and_normalized():
    a = shingles("The cat sat on the mat and the dog ran away from it.")
    b = shingles("the  cat\nsat ON the mat and the dog ran away from it.  ")
    assert a == b and len(a) == 6


def test_dedup_index_catches_overlap():
    idx = DedupIndex()
    idx.add("the quick brown fox jumps over the lazy dog and runs far away")
    assert not idx.is_fresh("the quick brown fox jumps over the lazy dog "
                            "and runs far away")
    assert idx.is_fresh("an entirely different sentence about astronomy")


def test_word_count_matches_phase0_counter():
    assert wc("hello, world! 42") == 3


def test_split_passages_bounds():
    long_text = (" ".join(["sentence one about a fox."] * 400))
    passages = split_passages(long_text)
    assert len(passages) >= 2
    for p in passages:
        assert 200 <= wc(p) <= 600


def test_strip_html_removes_tags_and_entities():
    html = "<p>Here &amp; there</p><code>x = 1</code> tail"
    out = strip_html(html)
    assert "Here & there" in out
    assert "x = 1" not in out
    assert "tail" in out


def test_clean_text_strips_urls_and_markdown():
    out = clean_text("see [the paper](https://x.org) and https://y.com ok")
    assert "http" not in out and "the paper" in out


def test_english_heuristic():
    en = ("the quick brown fox is here and it will not stay for long because "
          "the other animals are also waiting by the river for the moment "
          "when it runs back into the tall grass with its food and they "
          "can rest at last")
    assert looks_english(en)
    de = ("dreizehn zwanzig vierundvierzig hundert elf neunzig sieben "
          "achtundachtzig sechsundsechzig vierzig dreissig funfzehn "
          "sechzehn siebzehn achtzehn neunzehn zwanzig einundzwanzig "
          "zweiundzwanzig dreiundzwanzig vierundzwanzig") * 2
    assert not looks_english(de)
