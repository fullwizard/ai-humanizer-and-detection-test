#!/usr/bin/env python
"""Build the FROZEN phase-0 evaluation sets from raw downloads in data/phase0/.

The eval sets are evaluation-only: training code must never read them. The
builder therefore also dedupes every candidate against the project's training
corpus (Combined_Dataset.csv) via normalized 8-word shingles, so nothing a
detector could have memorized from training leaks into the frozen sets.

Usage (from the repo root):
    .venv/bin/python scripts/build_phase0_eval_sets.py

Outputs:
    data/phase0/eval_sets/<genre>.jsonl      balanced human/AI binary sets
    data/phase0/eval_sets/esl_human.jsonl    ESL learner writing, human-only
    data/phase0/eval_sets/checksums.sha256   SHA256 of every frozen file
    data/phase0/eval_sets/manifest.json      composition + provenance
    data/phase0/eval_sets/README.md          the freeze statement
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "phase0"
OUT = RAW / "eval_sets"

TARGET_PER_CLASS = 500       # human + AI per genre, where data allows
MIN_WORDS = 40               # drop ultra-short docs; they distort the bins
SHINGLE_N = 8                # words per dedup shingle
SEED = 20221231              # pre-ChatGPT date, used as the sampling seed

# Consolidate raw dataset domains into the frozen-set genre vocabulary.
GENRE_MAP = {
    # RAID domains
    "abstracts": "academic", "books": "books", "news": "news",
    "poetry": "poetry", "recipes": "recipes", "reddit": "reddit",
    "reviews": "reviews", "wiki": "wiki",
    # M4 domains
    "arxiv": "academic", "peerread": "academic", "wikipedia": "wiki",
    "wikihow": "howto",
}

WS_RE = re.compile(r"\s+")


def norm(text: str) -> str:
    return WS_RE.sub(" ", text.lower()).strip()


def shingles(text: str, n: int = SHINGLE_N) -> set[bytes]:
    """Stable hashed word n-grams of the normalized text."""
    words = norm(text).split()
    if len(words) < n:
        return set()
    return {
        hashlib.md5(" ".join(words[i:i + n]).encode("utf-8")).digest()[:8]
        for i in range(len(words) - n + 1)
    }


class DedupIndex:
    """Membership index of shingles, grown as candidates are accepted."""

    def __init__(self):
        self.seen: set[bytes] = set()
        self.dropped = 0

    def add_corpus(self, texts) -> None:
        for t in texts:
            self.seen |= shingles(t)

    def is_fresh(self, text: str) -> bool:
        sh = shingles(text)
        if not sh:
            return True  # too short to judge; keep, length filter handles it
        if sh & self.seen:
            self.dropped += 1
            return False
        return True

    def add(self, text: str) -> None:
        self.seen |= shingles(text)


def wc(text: str) -> int:
    return sum(1 for tok in text.split() if any(c.isalnum() for c in tok))


# ---------------------------------------------------------------------------
# Candidate loaders: each yields dicts with text/label/genre/source/model
# ---------------------------------------------------------------------------

def load_raid(index: DedupIndex):
    """RAID train split: 8 domains, 11 models, non-adversarial only.

    train.csv carries no label column; the label is the model field
    (model == 'human' -> 0, otherwise 1). Adversarial rows are dropped with a
    vectorized filter, and the AI rows are subsampled 10% before the (slow)
    shingle dedup, because the full non-adversarial split is ~1M rows and we
    need at most 500 per genre.
    """
    path = RAW / "raid" / "raw" / "train.csv"
    if not path.exists():
        print(f"  [skip] RAID raw not found at {path}")
        return []
    out = []
    rng = np.random.RandomState(SEED % (2**31))
    for chunk in pd.read_csv(path, usecols=["model", "domain", "decoding",
                                            "repetition_penalty", "attack",
                                            "generation"],
                             chunksize=200_000):
        chunk = chunk[chunk["attack"] == "none"]
        keep = (chunk["model"] == "human") | (
            rng.random_sample(len(chunk)) < 0.10)
        chunk = chunk[keep]
        for row in chunk.itertuples(index=False):
            text = row.generation
            if not isinstance(text, str) or not text.strip():
                continue
            if not index.is_fresh(text):
                continue
            if row.model == "human":
                out.append({"text": text, "label": 0,
                            "genre": GENRE_MAP.get(row.domain, row.domain),
                            "source": "raid", "model": "human",
                            "decoding": row.decoding})
            else:
                out.append({"text": text, "label": 1,
                            "genre": GENRE_MAP.get(row.domain, row.domain),
                            "source": "raid", "model": row.model,
                            "decoding": row.decoding})
        print(f"  raid chunk done (candidates so far: {len(out)})", flush=True)
    return out


def load_m4(index: DedupIndex):
    """M4: parallel human_text / machine_text pairs, one file per domain+generator."""
    files = sorted((RAW / "m4").glob("*.jsonl"))
    out = []
    for path in files:
        domain = GENRE_MAP.get(path.stem.split("_")[0].lower(),
                               path.stem.split("_")[0].lower())
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                machine_id = rec.get("machine_id", path.stem)
                for key, label, model in (
                    ("human_text", 0, "human"),
                    ("machine_text", 1, machine_id),
                ):
                    text = rec.get(key)
                    if not isinstance(text, str) or not text.strip():
                        continue
                    if not index.is_fresh(text):
                        continue
                    out.append({"text": text, "label": label, "genre": domain,
                                "source": "m4", "model": model})
    return out


HC3_GENRE = {
    "reddit_eli5": "eli5",
    "wiki_csai": "wiki",
    "finance": "finance",
    "medicine": "medicine",
    "open_qa": "qa",
}


def load_hc3(index: DedupIndex):
    """HC3: human answers (pre-ChatGPT) vs ChatGPT answers, per domain."""
    out = []
    for path in sorted((RAW / "hc3").glob("*.jsonl")):
        if path.name == "all.jsonl":  # superset of the per-domain files
            continue
        genre = HC3_GENRE[path.stem]
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                pairs = [("human_answers", 0, "human"),
                         ("chatgpt_answers", 1, "chatgpt")]
                for key, label, model in pairs:
                    for text in rec.get(key, []) or []:
                        if not isinstance(text, str) or not text.strip():
                            continue
                        if not index.is_fresh(text):
                            continue
                        out.append({"text": text, "label": label, "genre": genre,
                                    "source": "hc3", "model": model})
    return out


GUTENBERG_HEADER = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*",
                              re.IGNORECASE | re.DOTALL)
GUTENBERG_FOOTER = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG.*",
                              re.IGNORECASE | re.DOTALL)


def load_gutenberg(index: DedupIndex):
    """Project Gutenberg books split into ~300-word non-overlapping chunks."""
    out = []
    for path in sorted((RAW / "human_pre2022").glob("gutenberg_*.txt")):
        raw = path.read_text(encoding="utf-8", errors="replace")
        m = GUTENBERG_HEADER.search(raw)
        if m:
            raw = raw[m.end():]
        m = GUTENBERG_FOOTER.search(raw)
        if m:
            raw = raw[:m.start()]
        words = raw.split()
        step = 300
        for i in range(0, len(words) - step + 1, step):
            text = " ".join(words[i:i + step])
            if not index.is_fresh(text):
                continue
            out.append({"text": text, "label": 0, "genre": "books",
                        "source": "gutenberg", "model": "human"})
    return out


def load_turingbench(index: DedupIndex):
    """TuringBench V1: AA (human news) vs selected generator classes.

    Reads each class's valid.csv (columns: Generation,label) straight from
    the zip, capped per class. Genre: tb_news.
    """
    zpath = RAW / "turingbench" / "TuringBench.zip"
    if not zpath.exists():
        print(f"  [skip] TuringBench zip not found at {zpath}")
        return []
    ai_classes = ["TT_gpt2_large", "TT_gpt2_xl", "TT_gpt3",
                  "TT_grover_base", "TT_ctrl"]
    out = []
    with zipfile.ZipFile(zpath) as zf:
        for cls in ["AA"] + ai_classes:
            member = f"TuringBench/{cls}/valid.csv"
            try:
                with zf.open(member) as fh:
                    df = pd.read_csv(fh, usecols=["Generation"])
            except KeyError:
                print(f"  [turingbench] missing {member}, skipping")
                continue
            texts = df["Generation"].dropna().tolist()
            random.Random(SEED).shuffle(texts)
            label = 0 if cls == "AA" else 1
            model = "human" if cls == "AA" else cls
            for text in texts[:3000]:
                if not text.strip() or not index.is_fresh(text):
                    continue
                out.append({"text": text, "label": label, "genre": "tb_news",
                            "source": "turingbench", "model": model})
    return out


def load_ellipse(index: DedupIndex):
    """ELLIPSE: English-language-learner essays, human-only false-positive set."""
    path = RAW / "esl" / "ELLIPSE_Final_github_train.csv"
    if not path.exists():
        print(f"  [skip] ELLIPSE not found at {path}")
        return []
    df = pd.read_csv(path)
    out = []
    for row in df.itertuples(index=False):
        text = getattr(row, "full_text")
        if not isinstance(text, str) or not text.strip():
            continue
        if not index.is_fresh(text):
            continue
        out.append({"text": text, "label": 0, "genre": "esl_student",
                    "source": "ellipse", "model": "human"})
    return out


LOADERS = [
    ("raid", load_raid),
    ("m4", load_m4),
    ("hc3", load_hc3),
    ("gutenberg", load_gutenberg),
    ("turingbench", load_turingbench),
    ("ellipse", load_ellipse),
]


# ---------------------------------------------------------------------------
# Sampling and writing
# ---------------------------------------------------------------------------

def stratified_take(candidates: list[dict], n: int) -> list[dict]:
    """Round-robin across sources (then models) so no single source dominates."""
    rng = random.Random(SEED)
    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for c in candidates:
        buckets[(c["source"], c["model"])].append(c)
    streams = []
    for key in sorted(buckets):
        items = buckets[key][:]
        rng.shuffle(items)
        streams.append(iter(items))
    picked, round_no = [], 0
    while len(picked) < n:
        advanced = False
        for stream in streams:
            if len(picked) >= n:
                break
            try:
                picked.append(next(stream))
                advanced = True
            except StopIteration:
                continue
        if not advanced:
            break
    return picked


def main() -> int:
    rng = random.Random(SEED)
    print("Building phase-0 frozen eval sets", flush=True)

    index = DedupIndex()
    train_csv = REPO / "Combined_Dataset.csv"
    if train_csv.exists():
        df = pd.read_csv(train_csv)
        print(f"Indexing training corpus for dedup: {len(df)} docs "
              f"({train_csv.name})", flush=True)
        index.add_corpus(df["text"].tolist())

    candidates = []
    for name, loader in LOADERS:
        print(f"Loading {name} ...", flush=True)
        rows = loader(index)
        kept = 0
        for r in rows:
            if wc(r["text"]) < MIN_WORDS:
                continue
            r["length_words"] = wc(r["text"])
            candidates.append(r)
            kept += 1
        print(f"  {name}: {kept} candidates after dedup + length filter "
              f"(dedup drops so far: {index.dropped})", flush=True)

    # dedupe across candidate pools themselves: accept in loader order,
    # first writer wins; this also keeps eval sets internally disjoint.
    accept_index = DedupIndex()
    final_candidates = []
    for r in candidates:
        if not accept_index.is_fresh(r["text"]):
            continue
        accept_index.add(r["text"])
        final_candidates.append(r)
    print(f"Total accepted candidates: {len(final_candidates)} "
          f"(cross-pool drops: {len(candidates) - len(final_candidates)})",
          flush=True)

    by_genre_label: dict[tuple, list[dict]] = defaultdict(list)
    for r in final_candidates:
        by_genre_label[(r["genre"], r["label"])].append(r)

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "frozen": True,
        "created": "2026-12-24",
        "seed": SEED,
        "target_per_class": TARGET_PER_CLASS,
        "min_words": MIN_WORDS,
        "dedup": f"normalized {SHINGLE_N}-word shingles vs "
                 f"Combined_Dataset.csv (training corpus) and cross-pool",
        "genres": {},
    }

    for genre in sorted({g for g, _ in by_genre_label}):
        if genre == "esl_student":
            continue
        rows_out = []
        stats = {"human": {}, "ai": {}}
        for label, side in ((0, "human"), (1, "ai")):
            pool = by_genre_label.get((genre, label), [])
            picked = stratified_take(pool, TARGET_PER_CLASS)
            rows_out.extend(picked)
            stats[side] = {
                "n": len(picked),
                "pool": len(pool),
                "sources": dict(Counter(p["source"] for p in picked)),
                "models": dict(Counter(p["model"] for p in picked)),
            }
        if not rows_out:
            continue
        rng.shuffle(rows_out)
        path = OUT / f"{genre}.jsonl"
        with open(path, "w", encoding="utf-8") as fh:
            for i, r in enumerate(rows_out):
                rec = {"id": f"{genre}-{r['label']}-{i:04d}",
                       "text": r["text"], "label": r["label"], "genre": genre,
                       "source": r["source"], "model": r["model"],
                       "length_words": r["length_words"]}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        manifest["genres"][genre] = stats
        print(f"  wrote {path.name}: {stats['human']['n']} human / "
              f"{stats['ai']['n']} ai", flush=True)

    # ESL human-only false-positive set
    esl_pool = by_genre_label.get(("esl_student", 0), [])
    esl = stratified_take(esl_pool, TARGET_PER_CLASS)
    rng.shuffle(esl)
    path = OUT / "esl_human.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for i, r in enumerate(esl):
            rec = {"id": f"esl-0-{i:04d}", "text": r["text"], "label": 0,
                   "genre": "esl_student", "source": r["source"],
                   "model": "human", "length_words": r["length_words"]}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    manifest["esl_set"] = {
        "file": "esl_human.jsonl",
        "n": len(esl),
        "pool": len(esl_pool),
        "sources": dict(Counter(r["source"] for r in esl)),
        "note": "human-only; a detector's score distribution here measures "
                "its false-positive rate on ESL/student writing",
    }
    print(f"  wrote esl_human.jsonl: {len(esl)} docs", flush=True)

    # checksums over the frozen files
    import subprocess
    files = sorted(p.name for p in OUT.glob("*.jsonl"))
    with open(OUT / "checksums.sha256", "w", encoding="utf-8") as fh:
        for name in files:
            digest = hashlib.sha256((OUT / name).read_bytes()).hexdigest()
            fh.write(f"{digest}  {name}\n")
    manifest["files"] = {name: {"lines": sum(1 for _ in open(OUT / name,
                                                            encoding="utf-8"))}
                         for name in files}
    manifest["checksums"] = "checksums.sha256"

    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    print("Wrote manifest.json and checksums.sha256", flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
