#!/usr/bin/env python
"""Build the register-diverse Phase-2 training dataset.

Sources (all free):
  RAID train.csv (re-downloaded)   base AI: gpt2/gpt3/mpt/mistral/cohere (+ chat
                                   models for contrast) + RAID human docs
  M4 jsonl                         davinci/flant5/bloomz AI + matched human
  TuringBench zip                  TT_gpt2_*/TT_ctrl/TT_grover_base news AI + TB human
  OpenAI GPT-2 output dataset      small-117M AI + WebText human
  HC3 reddit_eli5                  messy human reddit answers (+ chatgpt answers)
  local GPT-2 pool mirrors         scripts/generate_register_local.py output

Outputs:
  data/register/dataset.csv        text,type,source,model,domain,register
  data/register/manifest.json      per-source counts + dedup accounting

Dedup: normalized 8-word shingles against
  (a) the FROZEN phase-0 eval sets (evaluation-only — must stay clean),
  (b) Combined_Dataset.csv (the existing training corpus),
  (c) the phase-1 dataset, and cross-source within this build.
The shingle code is copied verbatim from scripts/build_phase0_eval_sets.py.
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

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
EVAL = REPO / "data" / "phase0" / "eval_sets"
OUT = REPO / "data" / "register"
SEED = 20221231
MIN_WORDS = 40
MAX_WORDS = 400
SHINGLE_N = 8

# RAID base (non-chat) generator names -> keep for the base register
RAID_BASE = {"gpt2", "gpt3", "mpt", "mistral", "cohere", "davinci", "grover",
             "bloomz", "ctrl", "command-x", "command_x", "nyala", "bloomz-chat"}
RAID_CHAT = {"chatgpt", "gpt4", "llama-chat", "cohere-chat", "mistral-chat",
             "mpt-chat", "nyala-chat", "gpt4-chat", "dolly", "oasst", "alpaca"}

# TuringBench base-generator classes to draw from
TB_CLASSES = ["TT_gpt2_small", "TT_gpt2_medium", "TT_gpt2_large", "TT_gpt2_xl",
              "TT_ctrl", "TT_grover_base", "TT_gpt3", "TT_xlnet", "TT_fair_wmt19"]


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def shingles(text: str, n: int = SHINGLE_N) -> set[bytes]:
    words = norm(text).split()
    if len(words) < n:
        return set()
    return {hashlib.md5(" ".join(words[i:i + n]).encode("utf-8")).digest()[:8]
            for i in range(len(words) - n + 1)}


class Dedup:
    def __init__(self):
        self.seen: set[bytes] = set()
        self.dropped = Counter()

    def add_corpus(self, texts, name: str) -> None:
        for t in texts:
            self.seen |= shingles(t)

    def fresh(self, text: str, name: str) -> bool:
        sh = shingles(text)
        if sh and (sh & self.seen):
            self.dropped[name] += 1
            return False
        self.seen |= sh
        return True


def wc(t: str) -> int:
    return len(t.split())


def clip(text: str) -> str | None:
    t = re.sub(r"\s+", " ", text).strip()
    if wc(t) < MIN_WORDS:
        return None
    if wc(t) > MAX_WORDS:
        # cut at the last sentence end within budget
        m = list(re.finditer(r"[.!?](?=\s|$)", t[: wc(t) - MAX_WORDS + 40] or t))
        cut = m[-1].end() if m else MAX_WORDS
        t = t[:cut].strip()
        if wc(t) < MIN_WORDS:
            return None
    return t


def main() -> int:
    rng = random.Random(SEED)
    OUT.mkdir(exist_ok=True)
    ded = Dedup()

    # corpora already used in training / evaluation that must stay disjoint
    comb = pd.read_csv(REPO / "Combined_Dataset.csv")
    ded.add_corpus(comb["text"].tolist(), "combined-prior")
    p1 = pd.read_csv(REPO / "data" / "phase1" / "dataset.csv")
    ded.add_corpus(p1["text"].tolist(), "phase1-prior")
    eval_texts = []
    for p in sorted(EVAL.glob("*.jsonl")):
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    eval_texts.append(json.loads(line)["text"])
    ded.add_corpus(eval_texts, "frozen-eval")
    print(f"dedup index primed: {len(ded.seen)} shingles", flush=True)

    rows: list[dict] = []

    def add(text, typ, source, model, domain, register):
        if not isinstance(text, str):
            if isinstance(text, list):
                text = " ".join(str(x) for x in text)
            else:
                return
        t = clip(text)
        if t is None:
            return
        if ded.fresh(t, f"{source}:{model}"):
            rows.append({"text": t, "type": typ, "source": source,
                         "model": model, "domain": domain, "register": register})

    # ---------------- RAID ----------------
    raid_path = REPO / "data" / "phase0" / "raid" / "raw" / "train.csv"
    if raid_path.exists():
        print("reading RAID (chunked)...", flush=True)
        RES_CAP = 250  # reservoir size per model-domain bucket
        CAP = 70       # AI drawn per model-domain bucket
        HUMAN_CAP = 250  # human docs drawn per domain
        buckets: dict[tuple, list] = defaultdict(list)
        counts: dict[tuple, int] = defaultdict(int)
        seen_gen: set[str] = set()
        n_rows = n_none = 0
        for chunk in pd.read_csv(raid_path, usecols=["model", "domain",
                                                     "generation", "attack"],
                                 chunksize=200_000):
            n_rows += len(chunk)
            chunk = chunk[chunk["attack"] == "none"]
            n_none += len(chunk)
            for r in chunk.itertuples(index=False):
                if r.generation in seen_gen:
                    continue
                seen_gen.add(r.generation)
                key = (r.model, r.domain)
                counts[key] += 1
                # reservoir sampling, k = CAP
                if len(buckets[key]) < RES_CAP:
                    buckets[key].append(r.generation)
                else:
                    j = rng.randint(0, counts[key])
                    if j < RES_CAP:
                        buckets[key][j] = r.generation
        print(f"RAID rows={n_rows} attack=none {n_none} "
              f"buckets={len(buckets)}", flush=True)
        for (model, domain), gens in sorted(buckets.items()):
            is_base = model in RAID_BASE
            reg = "base_ai" if is_base else ("chat_ai" if model in RAID_CHAT else None)
            if reg is None:
                continue
            for g in rng.sample(gens, min(CAP, len(gens))):
                add(g, 1, "raid", model, domain, reg)
        # RAID human docs
        hbuckets: dict[str, list] = defaultdict(list)
        for (model, domain), gens in buckets.items():
            if model == "human":
                for g in rng.sample(gens, min(HUMAN_CAP, len(gens))):
                    add(g, 0, "raid", "human", domain, "human")
        del buckets, seen_gen
        print(f"RAID done: {len(rows)} rows so far", flush=True)

    # ---------------- M4 ----------------
    m4dir = REPO / "data" / "phase0" / "m4" / "raw"
    M4_AI_CAP = 60    # AI per file
    M4_HUMAN_CAP = 100  # human per file
    for path in sorted(m4dir.glob("*.jsonl")):
        model = path.stem.split("_", 1)[1].lower()
        domain = path.stem.split("_", 1)[0]
        reg = "base_ai" if model in {"davinci", "flant5", "bloomz"} else "chat_ai"
        humans, n_ai = [], 0
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                humans.append(r.get("human_text", ""))
                before = len(rows)
                if n_ai < M4_AI_CAP:
                    add(r.get("machine_text", ""), 1, "m4", model, domain, reg)
                n_ai += len(rows) - before
        for h in rng.sample(humans, min(len(humans), M4_HUMAN_CAP)):
            add(h, 0, "m4", "human", domain, "human")
        print(f"M4 {path.stem}: {len(rows)} rows so far", flush=True)

    # ---------------- TuringBench ----------------
    tbzip = REPO / "data" / "phase0" / "turingbench" / "TuringBench.zip"
    if tbzip.exists():
        import io
        with zipfile.ZipFile(tbzip) as z:
            for cls in TB_CLASSES:
                name = f"TuringBench/{cls}/valid.csv"
                if name not in z.namelist():
                    print(f"TB {cls}: not found in zip", flush=True)
                    continue
                csv = pd.read_csv(io.BytesIO(z.read(name)), engine="python",
                                  on_bad_lines="skip")
                texts = [str(t) for t in csv["Generation"].tolist()
                         if wc(str(t)) >= MIN_WORDS]
                rng.shuffle(texts)
                for t in texts[:60]:
                    add(t, 1, "turingbench", cls, "news", "base_ai")
        print(f"TuringBench done: {len(rows)} rows so far", flush=True)

    # ---------------- OpenAI GPT-2 output dataset ----------------
    for fname, model, reg in [("small-117M.train.jsonl", "gpt2-117M", "base_ai"),
                              ("webtext.train.jsonl", "human", "human")]:
        path = REPO / "data" / "phase0" / "gpt2out" / fname
        if not path.exists():
            continue
        typ = 1 if reg == "base_ai" else 0
        kept = 0
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                t = r.get("text", "")
                if reg == "base_ai" and kept >= 400:
                    break
                if reg == "human":
                    if kept >= 1000:
                        break
                before = len(rows)
                add(t, typ, "gpt2out", model, "webtext", reg)
                kept += len(rows) - before
        print(f"{fname}: kept {kept}", flush=True)

    # ---------------- HC3 (messy human reddit answers + chatgpt) ----------------
    for fname in ["reddit_eli5.jsonl", "open_qa.jsonl", "wiki_csai.jsonl",
                  "medicine.jsonl"]:
        path = REPO / "data" / "phase0" / "hc3" / fname
        if not path.exists():
            continue
        domain = {"reddit_eli5.jsonl": "eli5", "open_qa.jsonl": "qa",
                  "wiki_csai.jsonl": "wiki", "medicine.jsonl": "medicine"}[fname]
        nh = nai = 0
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                for h in r.get("human_answers", []):
                    if nh < 800:
                        before = len(rows)
                        add(h, 0, "hc3", "human", domain, "human")
                        nh += len(rows) - before
                for a in r.get("chatgpt_answers", []):
                    if nai < 100:
                        before = len(rows)
                        add(a, 1, "hc3", "chatgpt", domain, "chat_ai")
                        nai += len(rows) - before
        print(f"HC3 {fname}: human={nh} chatgpt={nai}", flush=True)

    # ---------------- local pool-matched base-model generations ----------------
    for path in sorted((OUT / "raw").glob("*.jsonl")):
        model = path.stem
        ng = 0
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if not r.get("ok"):
                    continue
                before = len(rows)
                add(r["text"], 1, "local-gpt2", model, "pool", "base_ai")
                ng += len(rows) - before
        print(f"local {model}: kept {ng}", flush=True)

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "dataset.csv", index=False)

    manifest = {
        "frozen": False,
        "seed": SEED,
        "purpose": "register-diverse retraining data (base-LM AI + matched human)",
        "dedup": ("normalized 8-word shingles vs frozen phase-0 eval sets, "
                  "Combined_Dataset.csv, phase-1 dataset, and cross-source"),
        "dedup_dropped": dict(ded.dropped),
        "counts": {
            "total": len(df),
            "by_type": df["type"].value_counts().to_dict(),
            "by_register": df["register"].value_counts().to_dict(),
            "by_source": df["source"].value_counts().to_dict(),
            "by_model": df["model"].value_counts().to_dict(),
            "by_source_register": {
                "|".join(k if isinstance(k, tuple) else (k,)): int(v)
                for k, v in df.groupby(["source", "register"]).size().items()
            },
        },
    }
    with open(OUT / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, default=str)
    print(json.dumps(manifest["counts"], indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
