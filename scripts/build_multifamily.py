"""Assemble the multi-family dataset from the raw per-model JSONL files.

Inputs:
    data/multifamily/raw/<slug>.jsonl      (one file per model; see generate_multifamily.py)
    data/deepseek/human_5000.csv           (human texts, type 0)

Outputs:
    data/multifamily/dataset.csv   columns: text,type,source,model,domain
    data/multifamily/metadata.json models, counts, tokens, cost estimate

Inclusion rule for AI rows: a generation is kept if it is non-empty, is not a
refusal, ends with sentence punctuation, and its length is sane (>= genlib's
per-domain lower bound). We deliberately do NOT enforce genlib's *upper* bound
for stories: genlib's story cap (175 words) is calibrated to DeepSeek and every
other family overshoots it, so enforcing it would drop most stories from most
families and break the matched-prompt design. Every model is run on the SAME 250
fixed prompts, so all families are comparable. The strict genlib verdict is kept
in the raw JSONL (`ok`/`reason`).
"""
import glob
import json
import os
import re
import sys
from datetime import date

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import genlib  # noqa: E402

RAW_DIR = "data/multifamily/raw"
HUMAN_CSV = "data/deepseek/human_5000.csv"
OUT_CSV = "data/multifamily/dataset.csv"
OUT_META = "data/multifamily/metadata.json"

# model slug -> (router id, family/lab)
MODELS = {
    "claude-sonnet-5":    ("[AN] Claude Sonnet 5 - Anthropic",        "anthropic"),
    "gpt-4o":             ("[GH] gpt-4o - GitHub Copilot",            "openai"),
    "glm-4.6":            ("[ZAI] GLM 4.6 - Z.AI",                    "zhipu"),
    "qwen-3.8-max":       ("[FW] Qwen 3.8 Max - Fireworks",           "alibaba"),
    "kimi-k3":            ("[FW] Kimi K3 - Fireworks",                "moonshot"),
    "minimax-m3":         ("[FW] MiniMax M3 - Fireworks",             "minimax"),
    "nemotron-3-ultra":   ("[FW] Nemotron 3 Ultra NVFP4 - Fireworks", "nvidia"),
    "deepseek-4.1-flash": ("[FW] DeepSeek 4.1 Flash - Fireworks",     "deepseek"),
}

DOMAIN_MIN = {"sci": 40, "story": 45}
HUMAN_PER_DOMAIN = 1000          # balanced against 2000 AI rows
HUMAN_SEED = 42
COST_PER_MTOK = 0.60             # rough blended estimate (USD / 1M tokens)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def keep(text: str, domain: str) -> bool:
    if not text or not text.strip():
        return False
    t = text.strip()
    if genlib.REFUSAL_RE.match(t):
        return False
    if not re.search(r"[.!?]\s*$", t):
        return False
    wc = genlib.word_count(t)
    if wc < DOMAIN_MIN[domain] or wc > 700:
        return False
    return True


def load_model(slug: str):
    """Return (rows, tokens, n_attempts, n_ok_strict, n_dropped)."""
    path = os.path.join(RAW_DIR, f"{slug}.jsonl")
    if not os.path.exists(path):
        return [], 0, 0, 0, 0
    by_id, order = {}, []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r["id"] not in by_id:
            order.append(r["id"])
        by_id[r["id"]] = r          # last write wins on re-runs
    rows, tokens, n_ok, n_drop, seen = [], 0, 0, 0, set()
    for rid in order:
        r = by_id[rid]
        tokens += r.get("usage", {}).get("total", 0)
        if r.get("ok"):
            n_ok += 1
        if not keep(r["text"], r["domain"]):
            n_drop += 1
            continue
        key = norm(r["text"])
        if key in seen:
            n_drop += 1
            continue
        seen.add(key)
        rows.append(r)
    return rows, tokens, len(by_id), n_ok, n_drop


def main():
    ai_rows = []
    meta_models = []
    total_tokens = 0
    for slug, (model_id, family) in MODELS.items():
        rows, tokens, n_att, n_ok, n_drop = load_model(slug)
        total_tokens += tokens
        per = {"sci": 0, "story": 0}
        for r in rows:
            ai_rows.append({
                "text": r["text"], "type": 1,
                "source": f"{slug}-{r['domain']}", "model": slug,
                "domain": r["domain"],
            })
            per[r["domain"]] += 1
        meta_models.append({
            "slug": slug, "model_id": model_id, "family": family,
            "attempts": n_att, "kept": len(rows),
            "kept_by_domain": per, "strict_ok": n_ok, "dropped": n_drop,
            "tokens": tokens,
        })
        print(f"{slug:20s} attempts={n_att:4d} kept={len(rows):4d} "
              f"(sci={per['sci']}, story={per['story']}) strict_ok={n_ok:4d} "
              f"dropped={n_drop}")

    # Human rows (type 0), balanced sample, deterministic.
    hdf = pd.read_csv(HUMAN_CSV)
    hdf = hdf[hdf["type"] == 0]
    sci = hdf[hdf["source"].str.contains("abstract")].reset_index(drop=True)
    sto = hdf[~hdf["source"].str.contains("abstract")].reset_index(drop=True)
    sci = sci.sample(n=min(HUMAN_PER_DOMAIN, len(sci)), random_state=HUMAN_SEED)
    sto = sto.sample(n=min(HUMAN_PER_DOMAIN, len(sto)), random_state=HUMAN_SEED)
    human_rows = []
    for _, r in sci.iterrows():
        human_rows.append({"text": r["text"], "type": 0, "source": r["source"],
                           "model": "human", "domain": "sci"})
    for _, r in sto.iterrows():
        human_rows.append({"text": r["text"], "type": 0, "source": r["source"],
                           "model": "human", "domain": "story"})

    out = pd.DataFrame(ai_rows + human_rows,
                       columns=["text", "type", "source", "model", "domain"])
    out = out.dropna(subset=["text"]).reset_index(drop=True)
    out.to_csv(OUT_CSV, index=False)
    print(f"\nwrote {OUT_CSV}: {len(out)} rows "
          f"(ai={sum(out.type == 1)}, human={sum(out.type == 0)})")

    meta = {
        "dataset": "ai-text-detection multi-family half",
        "date": str(date.today()),
        "description": ("AI texts from 8 model families generated on one fixed, "
                        "content-paired prompt set (250 prompts/model: 125 "
                        "scientific-abstract, 125 short-fiction), plus a balanced "
                        "sample of the existing human pool as the shared negative "
                        "class. Intended for leave-one-family-out detection "
                        "experiments."),
        "ai_router": "https://router.rewis/v1",
        "prompt_set": {"total": 250, "sci": 125, "story": 125,
                       "paired_with": HUMAN_CSV,
                       "note": "identical prompts for every model"},
        "generation": {"reasoning_effort": "none", "temperature": 1.0,
                       "max_tokens": 8000, "concurrency": 16},
        "inclusion_rule": ("non-empty, non-refusal, ends with punctuation, "
                           "wc>=genlib lower bound; genlib strict verdict kept in raw"),
        "models": meta_models,
        "counts": {
            "total": int(len(out)),
            "ai": int((out.type == 1).sum()),
            "human": int((out.type == 0).sum()),
            "human_per_domain": HUMAN_PER_DOMAIN,
            "human_seed": HUMAN_SEED,
            "by_model": {m["slug"]: m["kept"] for m in meta_models},
        },
        "tokens": {"total": total_tokens},
        "cost_usd_estimate": round(total_tokens / 1e6 * COST_PER_MTOK, 2),
        "cost_note": (f"rough estimate at ${COST_PER_MTOK}/M tokens blended; "
                      "actual per-model pricing differs"),
    }
    with open(OUT_META, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {OUT_META}: tokens={total_tokens/1e6:.2f}M "
          f"est_cost=${meta['cost_usd_estimate']}")


if __name__ == "__main__":
    main()
