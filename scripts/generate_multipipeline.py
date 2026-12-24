"""Generate the AI half of the MULTI-PIPELINE dataset.

Ten pipelines (model x temperature x template), each conditioned on a paired
human text from ``data/deepseek/human_5000.csv`` so the AI and human classes
share subject matter. All pipelines' jobs are issued under one shared
concurrency limit; results append to one resumable JSONL per pipeline under
``data/multipipeline/raw/<slug>.jsonl`` (ids already present are skipped, and
prompt composition is deterministic, so re-running is safe and cheap).

Adapted from ``scripts/generate.py`` (DeepSeek dataset) with the pipeline
config in ``mp_genlib``; per-job model/temperature/template.

    python scripts/generate_multipipeline.py --jobs 240           # full run
    python scripts/generate_multipipeline.py --jobs 4 --limit 12  # pilot
    python scripts/generate_multipipeline.py --only glm46-t10-formal --jobs 320
"""
import argparse
import asyncio
import json
import os
import random
import sys
import time

import pandas as pd
from openai import AsyncOpenAI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mp_genlib as M  # noqa: E402

BASE_URL = "https://router.rewis/v1"
SETTINGS = os.path.expanduser("~/.claude/settings.json")
CA = "/home/rewis/.local/share/caddy-ca/caddy-root.crt"
HUMAN_CSV = "data/deepseek/human_5000.csv"
OUT_DIR = "data/multipipeline/raw"


def load_key() -> str:
    with open(SETTINGS) as f:
        return json.load(f)["env"]["ANTHROPIC_AUTH_TOKEN"]


def load_human_pool(human_csv: str) -> dict:
    """Template -> list of paired human texts (abstracts / stories)."""
    df = pd.read_csv(human_csv)
    pools = {}
    for tmpl, tag in M.TEMPLATE_SOURCE.items():
        if tag == "abstract":
            pools[tmpl] = [t for t, s in zip(df["text"], df["source"])
                           if "abstract" in str(s)]
        else:
            pools[tmpl] = [t for t, s in zip(df["text"], df["source"])
                           if "abstract" not in str(s)]
    return pools


def build_jobs(pools: dict, slugs: list, jobs_per_pipeline: int) -> list:
    """Deterministic job list: id = <slug>-<NNNN>."""
    out = []
    for slug in slugs:
        _, _, template = M.PIPELINES[slug]
        pool = pools[template]
        for i in range(jobs_per_pipeline):
            out.append({
                "id": f"{slug}-{i:04d}",
                "slug": slug,
                "template": template,
                "prompt": M.compose_paired_prompt(pool[i % len(pool)], template, i),
            })
    return out


def load_done(path: str) -> set:
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(json.loads(line)["id"])
                except Exception:
                    continue
    return done


async def one(client, job, out_fh, lock, retries, counters):
    model, temperature, _ = M.PIPELINES[job["slug"]]
    delay = 1.0
    for attempt in range(retries):
        try:
            r = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": job["prompt"]}],
                max_tokens=8000, temperature=temperature)
            text = M.clean_output(r.choices[0].message.content)
            ok, why = M.is_valid(text, job["template"])
            u = r.usage
            rec = {
                "id": job["id"], "slug": job["slug"], "template": job["template"],
                "model": model, "temperature": temperature, "prompt": job["prompt"],
                "text": text, "ok": ok, "reason": why, "attempt": attempt + 1,
                "ts": time.time(),
                "usage": {"prompt": getattr(u, "prompt_tokens", 0),
                          "completion": getattr(u, "completion_tokens", 0),
                          "total": getattr(u, "total_tokens", 0)},
            }
            async with lock:
                fh = out_fh[job["slug"]]
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                counters["ok" if ok else "invalid"] += 1
                counters["done"] += 1
                counters["tok"] += rec["usage"]["total"]
                if counters["done"] % 50 == 0:
                    print(f"  {counters['done']} done, {counters['ok']} ok, "
                          f"{counters['invalid']} invalid, {counters['err']} err, "
                          f"{counters['tok']/1e6:.2f}M tok", flush=True)
            return
        except Exception as e:
            if attempt == retries - 1:
                async with lock:
                    counters["err"] += 1
                    counters["done"] += 1
                print(f"  FAIL {job['id']}: {type(e).__name__}: "
                      f"{str(e)[:160]}", flush=True)
                return
            await asyncio.sleep(delay + random.random())
            delay = min(delay * 2, 30)


async def run(args):
    os.environ.setdefault("SSL_CERT_FILE", CA)
    os.makedirs(args.out_dir, exist_ok=True)
    slugs = [args.only] if args.only else list(M.PIPELINES)
    pools = load_human_pool(args.pair)
    jobs = build_jobs(pools, slugs, args.jobs)
    if args.limit:
        jobs = jobs[:args.limit]

    handles = {}
    todo = []
    for slug in slugs:
        path = os.path.join(args.out_dir, f"{slug}.jsonl")
        done = load_done(path)
        todo.extend(j for j in jobs if j["slug"] == slug and j["id"] not in done)
        handles[slug] = open(path, "a")
    print(f"jobs={len(jobs)} todo={len(todo)} concurrency={args.concurrency}",
          flush=True)

    client = AsyncOpenAI(base_url=BASE_URL, api_key=load_key(), timeout=300,
                         max_retries=0)
    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    counters = {"done": 0, "ok": 0, "invalid": 0, "err": 0, "tok": 0}
    t0 = time.time()

    async def worker(job):
        async with sem:
            await one(client, job, handles, lock, args.retries, counters)

    try:
        await asyncio.gather(*(worker(j) for j in todo))
    finally:
        for fh in handles.values():
            fh.close()

    dt = time.time() - t0
    print(f"DONE {counters['done']} in {dt:.0f}s "
          f"({counters['done']/max(dt,1e-9):.2f}/s), ok={counters['ok']} "
          f"invalid={counters['invalid']} err={counters['err']} "
          f"tokens={counters['tok']/1e6:.2f}M", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--pair", default=HUMAN_CSV,
                    help="human CSV used to pair every AI prompt")
    ap.add_argument("--jobs", type=int, default=240,
                    help="jobs per pipeline (over-generate; keep first 150 valid)")
    ap.add_argument("--only", default=None, help="restrict to one pipeline slug")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="cap total jobs (pilot)")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
