"""Sample held-out human docs (essay + casual registers) from the frozen phase-0
eval sets to seed the Gemini OOD eval. The frozen sets are already 8-word-shingle
deduped against Combined_Dataset (training) and cross-pool; we re-verify against
Combined_Dataset here as a belt-and-braces check.

Output: data/gemini_ood/jobs.json — one job per (human doc, model) pair.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EVAL = Path("/home/rewis/projects/ai-humanizer-and-detection-test/.claude/worktrees/"
            "agent-a5d4867cb818f8d5a/data/phase0/eval_sets")
COMBINED = REPO / "Combined_Dataset.csv"
OUT = REPO / "data" / "gemini_ood" / "jobs.json"

N_ESSAY = 250   # academic.jsonl human
N_CASUAL = 250  # reddit + reviews human
WC_MIN, WC_MAX = 100, 450

SEED = 20221231


def shingles(text: str, n: int = 8) -> set[str]:
    toks = re.sub(r"\s+", " ", text.lower()).strip().split()
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def main() -> None:
    print("loading Combined_Dataset shingle index ...", flush=True)
    train_shingles: set[str] = set()
    with open(COMBINED, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            train_shingles |= shingles(row.get("text", ""))
    print(f"  {len(train_shingles):,} training 8-word shingles", flush=True)

    def human_docs(genre: str) -> list[dict]:
        rows = [json.loads(l) for l in open(EVAL / f"{genre}.jsonl", encoding="utf-8")
                if l.strip()]
        return [r for r in rows if r["label"] == 0 and r["model"] == "human"
                and WC_MIN <= r["length_words"] <= WC_MAX]

    rng = random.Random(SEED)
    picks: list[dict] = []

    essay_pool = human_docs("academic")
    rng.shuffle(essay_pool)
    casual_pool = human_docs("reddit") + human_docs("reviews")
    rng.shuffle(casual_pool)
    print(f"pools: essay {len(essay_pool)}, casual {len(casual_pool)}")

    def keep(doc: dict) -> bool:
        sh = shingles(doc["text"])
        return not (sh & train_shingles)

    # deterministic model assignment: first 200 -> flash, next 300 -> flash-lite,
    # alternating registers so each model covers both
    def assign(i: int) -> str:
        return "gemini-3.5-flash" if i < 200 else "gemini-3.5-flash-lite"

    jobs = []
    stats = {"essay": 0, "casual": 0}
    seen_ids = set()
    idx = 0
    while len(jobs) < N_ESSAY + N_CASUAL:
        # take alternately from essay and casual to fill 250/250
        want = "essay" if stats["essay"] < N_ESSAY and (
            stats["casual"] >= N_CASUAL or (idx % 2 == 0 and stats["essay"] < N_ESSAY)
        ) else "casual"
        pool = essay_pool if want == "essay" else casual_pool
        if not pool:
            want = "casual" if want == "essay" else "essay"
            pool = essay_pool if want == "essay" else casual_pool
            if not pool:
                break
        doc = pool.pop()
        if doc["id"] in seen_ids or not keep(doc):
            continue
        seen_ids.add(doc["id"])
        jobs.append({
            "job_id": f"{want}-{len(jobs):04d}",
            "register": want,
            "model": assign(len(jobs)),
            "human": {"id": doc["id"], "text": doc["text"],
                      "source": doc.get("source", ""), "genre": doc.get("genre", "")},
        })
        stats[want] += 1
        idx += 1

    print(f"jobs: {len(jobs)} | registers {stats} | "
          f"models { {m: sum(1 for j in jobs if j['model'] == m) for m in {j['model'] for j in jobs}} }")

    OUT.write_text(json.dumps(jobs, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
