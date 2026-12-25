"""Assemble data/gemini_ood/dataset.csv from the raw Gemini JSONL + paired humans.

Validates generated texts (length, refusal, markdown), dedupes 8-word shingles
against Combined_Dataset (training), every frozen phase-0 eval set, and the
paired human docs themselves. Writes columns: text,type,source,model,domain.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EVAL_GLOB = Path("/home/rewis/projects/ai-humanizer-and-detection-test/.claude/worktrees/"
                 "agent-a5d4867cb818f8d5a/data/phase0/eval_sets")
RAW = REPO / "data" / "gemini_ood" / "raw"
JOBS = REPO / "data" / "gemini_ood" / "jobs.json"
OUT = REPO / "data" / "gemini_ood" / "dataset.csv"
COMBINED = REPO / "Combined_Dataset.csv"

MIN_WORDS = 80
MAX_WORDS = 700
MARKDOWN_RE = re.compile(r"(^\s*#{1,6}\s+|\*\*|^\s*[-*]\s+|^\s*\d+\.\s+)", re.M)
REFUSAL_RE = re.compile(
    r"^(i'?m sorry|i apologi|i can'?t|i cannot|as an ai|i'?m unable)", re.I)


def shingles(text: str, n: int = 8) -> set[str]:
    toks = re.sub(r"\s+", " ", text.lower()).strip().split()
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def main() -> int:
    print("building shingle index (training + frozen eval sets) ...", flush=True)
    banned: set[str] = set()
    with open(COMBINED, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            banned |= shingles(row.get("text", ""))
    for p in sorted(EVAL_GLOB.glob("*.jsonl")):
        for line in p.open(encoding="utf-8"):
            if line.strip():
                banned |= shingles(json.loads(line)["text"])
    print(f"  {len(banned):,} banned 8-word shingles", flush=True)

    jobs = {j["job_id"]: j for j in json.loads(JOBS.read_text())}
    rows_out = []
    stats: dict[str, dict] = {}

    # human side (type 0) — the paired held-out docs
    for j in jobs.values():
        h = j["human"]
        rows_out.append({
            "text": h["text"], "type": 0, "source": h["source"],
            "model": "human", "domain": j["register"],
        })

    # AI side (type 1)
    for p in sorted(RAW.glob("*.jsonl")):
        gmodel = p.stem
        st = {"raw": 0, "ok": 0, "rejected_empty": 0, "rejected_markdown": 0,
              "rejected_refusal": 0, "rejected_len": 0, "rejected_dup": 0,
              "rejected_finish_len": 0}
        stats[gmodel] = st
        for line in p.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            st["raw"] += 1
            if not r["ok"] or not (r["generated"] or "").strip():
                st["rejected_empty"] += 1
                continue
            t = r["generated"].strip()
            if REFUSAL_RE.match(t):
                st["rejected_refusal"] += 1
                continue
            if MARKDOWN_RE.search(t):
                st["rejected_markdown"] += 1
                continue
            wc = len(t.split())
            if not MIN_WORDS <= wc <= MAX_WORDS:
                st["rejected_len"] += 1
                continue
            if r.get("finish") == "MAX_TOKENS":
                st["rejected_finish_len"] += 1
                continue
            sh = shingles(t)
            if sh & banned:
                st["rejected_dup"] += 1
                continue
            banned |= sh  # also dedupe AI-vs-AI
            job = jobs[r["job_id"]]
            rows_out.append({
                "text": t, "type": 1, "source": r["job_id"],
                "model": gmodel, "domain": job["register"],
            })
            st["ok"] += 1

    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["text", "type", "source", "model", "domain"])
        w.writeheader()
        w.writerows(rows_out)

    n_ai = sum(1 for r in rows_out if r["type"] == 1)
    print(f"wrote {OUT}: {len(rows_out)} rows ({n_ai} AI / {len(rows_out)-n_ai} human)")
    for g, st in stats.items():
        print(f"  {g}: {st}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
