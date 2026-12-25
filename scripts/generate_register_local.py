#!/usr/bin/env python
"""Free local generation of base-LM mirror text (GPT-2 family, CPU).

Prompts come from data/phase1/human_pool.csv — the SAME prompts/topics the
Phase-1 chat mirrors used — so the base-model generations are content-matched
mirrors of the human pool. Zero API spend.

Usage:
    .venv/bin/python scripts/generate_register_local.py \
        --models gpt2 --per-prompt 4 --out data/register/raw
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path(__file__).resolve().parents[1]
POOL = REPO / "data" / "phase1" / "human_pool.csv"


def clean(text: str, prompt: str) -> str | None:
    """Drop the echoed prompt, cut at a sentence end, enforce min words."""
    if text.startswith(prompt):
        text = text[len(prompt):]
    text = text.strip()
    # cut back to the last sentence boundary
    m = list(re.finditer(r"[.!?](?=\s|$)", text))
    if m:
        text = text[: m[-1].end()]
    text = text.replace("\n\n", "\n").strip()
    if len(text.split()) < 40:
        return None
    return text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["gpt2"])
    ap.add_argument("--per-prompt", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=220)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", default="data/register/raw")
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    out_dir = REPO / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    pool = pd.read_csv(POOL)
    prompts = [str(p) for p in pool["prompt"].tolist() if isinstance(p, str) and len(str(p).split()) >= 3]
    print(f"pool prompts: {len(prompts)}", flush=True)

    for model_name in args.models:
        out_path = out_dir / f"{model_name.replace('/', '_')}.jsonl"
        done_prompts = set()
        if out_path.exists():  # resume
            with open(out_path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        rec = json.loads(line)
                        done_prompts.add(rec["prompt_id"])
                    except Exception:
                        pass
        tok = AutoTokenizer.from_pretrained(model_name)
        tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(model_name)
        model.eval()

        jobs = [(i, p, s) for i, p in enumerate(prompts)
                for s in range(args.per_prompt) if (i, s) not in
                {(d // 10000, d % 10000) for d in done_prompts}]
        print(f"{model_name}: {len(jobs)} generations to run "
              f"({len(done_prompts)} already done)", flush=True)

        t0 = time.time()
        n_ok = 0
        with open(out_path, "a", encoding="utf-8") as out:
            for bi in range(0, len(jobs), args.batch_size):
                batch = jobs[bi:bi + args.batch_size]
                texts = [f"{p}\n\n" for _, p, _ in batch]
                enc = tok(texts, return_tensors="pt", padding=True,
                          truncation=True, max_length=160)
                with torch.no_grad():
                    gen = model.generate(
                        **enc, max_new_tokens=args.max_new_tokens,
                        do_sample=True, temperature=1.0, top_p=0.95,
                        pad_token_id=tok.eos_token_id,
                        repetition_penalty=1.15)
                for (pid, prompt, seed), inp, g in zip(batch, enc["input_ids"], gen):
                    new = tok.decode(g[inp.shape[-1]:],
                                     skip_special_tokens=True)
                    text = clean(new, "")
                    rec = {"prompt_id": pid * 10000 + seed, "model": model_name,
                           "domain": "pool", "prompt": prompt,
                           "text": text or "", "ok": bool(text)}
                    out.write(json.dumps(rec) + "\n")
                    n_ok += int(bool(text))
                if (bi // args.batch_size) % 10 == 0:
                    el = time.time() - t0
                    done = bi + len(batch)
                    print(f"  {model_name} {done}/{len(jobs)} ok={n_ok} "
                          f"({el/ max(done,1):.1f}s/gen, eta "
                          f"{el / max(done,1) * (len(jobs) - done) / 60:.0f}m)",
                          flush=True)
        print(f"{model_name}: kept {n_ok}/{len(jobs)} "
              f"in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
