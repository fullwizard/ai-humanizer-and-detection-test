#!/usr/bin/env python
"""Shared utilities for the pre-LLM human-text pools ingestion.

Pools live in data/pools/<pool>/ as:
  passages.jsonl  one JSON per line: {"text","pool","register","source","date","n_words"}
  manifest.json   provenance: source URL, snapshot date, license, download date,
                  doc/passages counts, date-proof
  passages.sample.jsonl  small committed sample (<= 5 MB)

Everything here is human text only, and everything must PROVABLY pre-date
ChatGPT (November 2022). Each pool builder documents its own date-proof.

Dedup mirrors the Phase-0 policy (scripts/build_phase0_eval_sets.py on the
phase0-eval-foundation branch): normalized 8-word shingles, membership-tested
against (a) the project training corpus Combined_Dataset.csv, (b) every frozen
phase-0 eval set, and (c) everything already accepted in the same pool.
"""

from __future__ import annotations

import hashlib
import json
import re
from html import unescape
from html.parser import HTMLParser
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
POOLS = REPO / "data" / "pools"

MIN_WORDS = 200          # drop passages shorter than this (spec: drop < 200)
PASSAGE_MIN, PASSAGE_MAX = 300, 600   # aligned with detector training length
SHINGLE_N = 8            # words per dedup shingle (Phase-0 policy)
WS_RE = re.compile(r"\s+")

# A small set of very common English words, for a cheap English-only filter.
_EN_MARKERS = {
    "the", "of", "and", "to", "in", "is", "that", "was", "for", "it", "with",
    "as", "on", "at", "by", "this", "from", "be", "are", "not", "have", "or",
    "an", "were", "which", "one", "had", "but", "has", "can", "will", "they",
    "their", "than", "other", "when", "what", "who", "all", "also", "into",
}


def norm(text: str) -> str:
    return WS_RE.sub(" ", text.lower()).strip()


def shingles(text: str, n: int = SHINGLE_N) -> set[bytes]:
    """Stable hashed word n-grams of the normalized text (Phase-0 approach)."""
    words = norm(text).split()
    if len(words) < n:
        return set()
    return {
        hashlib.md5(" ".join(words[i:i + n]).encode("utf-8")).digest()[:8]
        for i in range(len(words) - n + 1)
    }


class DedupIndex:
    """Membership index of 8-word shingles, grown as candidates are accepted."""

    def __init__(self) -> None:
        self.seen: set[bytes] = set()
        self.dropped_dup = 0
        self.dropped_short = 0
        self.dropped_nonenglish = 0

    def add_corpus(self, texts) -> None:
        for t in texts:
            self.seen |= shingles(t)

    def is_fresh(self, text: str) -> bool:
        sh = shingles(text)
        if not sh:
            return True   # too short to judge; length filter handles it
        if sh & self.seen:
            self.dropped_dup += 1
            return False
        return True

    def add(self, text: str) -> None:
        self.seen |= shingles(text)


def wc(text: str) -> int:
    """Word count matching the Phase-0 counter (alnum-bearing tokens)."""
    return sum(1 for tok in text.split() if any(c.isalnum() for c in tok))


def looks_english(text: str, min_ratio: float = 0.04) -> bool:
    """Cheap heuristic: enough common-English function words per token."""
    words = norm(text).split()
    if len(words) < 30:
        return False
    hits = sum(1 for w in words if w in _EN_MARKERS)
    return hits / len(words) >= min_ratio


class _TextExtractor(HTMLParser):
    """Text-only walk of an HTML fragment."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "code", "pre"):
            self._skip_depth += 1
        elif tag in ("p", "br", "li", "h1", "h2", "h3", "h4", "blockquote", "tr"):
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "code", "pre") and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data):
        if not self._skip_depth:
            self.parts.append(data)


def strip_html(html: str) -> str:
    """Strip HTML tags, unescape entities, collapse whitespace."""
    parser = _TextExtractor()
    try:
        parser.feed(html)
        parser.close()
    except Exception:
        text = unescape(re.sub(r"<[^>]+>", " ", html))
    else:
        text = "".join(parser.parts)
    return WS_RE.sub(" ", text).strip()


URL_RE = re.compile(r"https?://\S+|\[http[^\]]+\]|\[\d+\]")
MD_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")


def clean_text(text: str) -> str:
    """Strip URLs / reference markers / markdown link syntax, tidy whitespace."""
    text = unescape(text)
    text = URL_RE.sub(" ", text)
    text = MD_LINK_RE.sub(r"\1", text)
    return WS_RE.sub(" ", text).strip()


def split_passages(text: str, min_words: int = PASSAGE_MIN,
                   max_words: int = PASSAGE_MAX,
                   tail_min: int = MIN_WORDS):
    """Split a cleaned document into contiguous sentence-aligned passages.

    Greedily packs sentences until a passage is between min_words and
    max_words, then cuts. A final under-min tail is kept if it still has at
    least tail_min words. Returns passages (each 300-600, or 200-299 tail).
    """
    sentences = re.split(r"(?<=[.!?])\s+", text)
    out: list[str] = []
    buf: list[str] = []
    buf_words = 0
    for sent in sentences:
        n = wc(sent)
        if n == 0:
            continue
        buf.append(sent)
        buf_words += n
        if buf_words >= min_words:
            out.append(" ".join(buf))
            buf, buf_words = [], 0
    if buf and buf_words >= tail_min:
        out.append(" ".join(buf))
    # split any runaway single sentence longer than max
    final: list[str] = []
    for p in out:
        if wc(p) <= max_words:
            final.append(p)
            continue
        words = p.split()
        for i in range(0, len(words), max_words):
            chunk = words[i:i + max_words]
            if len(chunk) >= min_words:
                final.append(" ".join(chunk))
    return final


def load_refs() -> DedupIndex:
    """Dedup index pre-loaded with the project training corpus and every
    frozen phase-0 eval set (Phase-0 policy, see module docstring)."""
    idx = DedupIndex()

    import pandas as pd
    train = REPO / "Combined_Dataset.csv"
    if train.exists():
        df = pd.read_csv(train)
        for col in ("human_text", "human", "text", "Text"):
            if col in df.columns:
                idx.add_corpus(t for t in df[col].dropna().astype(str))
                break
        else:
            for col in df.columns:
                if df[col].dtype == object:
                    idx.add_corpus(df[col].dropna().astype(str))

    for path in sorted((POOLS / "_dedup_refs" / "eval_sets").glob("*.jsonl")):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # eval-set human texts are the contamination risk; AI texts
                # cannot collide with a human pool but are added for safety
                for key in ("human_text", "text", "generation"):
                    val = rec.get(key)
                    if isinstance(val, str) and val.strip():
                        idx.seen |= shingles(val)
    return idx


def write_passages(pool: str, register: str, records: list[dict],
                   sample_cap_mb: float = 5.0) -> dict:
    """Write passages.jsonl + passages.sample.jsonl for one pool, plus stats."""
    out_dir = POOLS / pool
    out_dir.mkdir(parents=True, exist_ok=True)
    n_bytes = 0
    n_sample = 0
    sample_cap = int(sample_cap_mb * 1e6)
    with open(out_dir / "passages.jsonl", "w", encoding="utf-8") as fh, \
         open(out_dir / "passages.sample.jsonl", "w", encoding="utf-8") as sfh:
        for rec in records:
            line = json.dumps(rec, ensure_ascii=False)
            fh.write(line + "\n")
            n_bytes += len(line) + 1
            if n_bytes <= sample_cap:
                sfh.write(line + "\n")
                n_sample += 1
    return {"passages": len(records),
            "bytes": n_bytes,
            "sample_rows": n_sample}
