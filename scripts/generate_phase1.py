"""Generate the Phase-1 mirror-pair AI texts.

Every router model runs on the SAME fixed job set (content-paired mirrors: each
prompt is built from one human-pool text via phase1_genlib.compose_paired_prompt),
so models are matched on source/topic and differ only by generator.

Raw (resumable) output: data/phase1/raw/<slug>.jsonl
Each record carries its prompt-token usage, so the manifest can sum spend.

    python scripts/generate_phase1.py                     # all models
    python scripts/generate_phase1.py --limit 2           # pilot: 2 jobs/model
    python scripts/generate_phase1.py --models glm-4.6    # one model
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
import phase1_genlib  # noqa: E402

BASE_URL = "https://router.rewis/v1"
SETTINGS = os.path.expanduser("~/.claude/settings.json")
CA = "/home/rewis/.local/share/caddy-ca/caddy-root.crt"
POOL_CSV = "data/phase1/human_pool.csv"
RAW_DIR = "data/phase1/raw"

# (model_id on the router, file slug, lab label) — ids verified vs /v1/models
MODELS = [
    ("[AN] Claude Sonnet 5 - Anthropic",       "claude-sonnet-5",     "anthropic"),
    ("[GH] gpt-4o - GitHub Copilot",           "gpt-4o",              "openai"),
    ("[ZAI] GLM 4.6 - Z.AI",                   "glm-4.6",             "zhipu"),
    ("[FW] Qwen 3.8 Max - Fireworks",          "qwen-3.8-max",        "alibaba"),
    ("[FW] Kimi K3 - Fireworks",               "kimi-k3",             "moonshot"),
    ("[FW] DeepSeek 4.1 Flash - Fireworks",    "deepseek-4.1-flash",  "deepseek"),
]


def load_key() -> str:
    with open(SETTINGS) as f:
        return json.load(f)["env"]["ANTHROPIC_AUTH_TOKEN"]


def build_jobs(n_per_domain: int) -> list:
    """Fixed, model-independent job list (identical prompts for every model)."""
    df = pd.read_csv(POOL_CSV)
    jobs = []
    for domain in ("essay", "casual"):
        sub = df[df["domain"] == domain].head(n_per_domain)
        for i, row in enumerate(sub.itertuples(index=False)):
            jobs.append({
                "id": f"{domain}-{i:05d}",
                "domain": domain,
                "src_words": int(row.source_words),
                "prompt": phase1_genlib.compose_paired_prompt(
                    row.text, "" if pd.isna(row.prompt) else str(row.prompt),
                    domain, i),
            })
    # interleave domains so a partial run still covers both
    out, ess, cas = [], [j for j in jobs if j["domain"] == "essay"], \
        [j for j in jobs if j["domain"] == "casual"]
    for a, b in zip(ess, cas):
        out.append(a)
        out.append(b)
    out.extend(ess[len(cas):])
    out.extend(cas[len(ess):])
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
                    rec = json.loads(line)
                    if rec.get("ok"):
                        done.add(rec["id"])
                except Exception:
                    continue
    return done


async def one(client, model_id, slug, family, job, out_fh, lock, retries,
              counters):
    delay = 1.0
    for attempt in range(retries):
        try:
            r = await client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": job["prompt"]}],
                max_tokens=4000, temperature=1.0,
                extra_body={"reasoning_effort": "none"})
            msg = r.choices[0].message
            if not msg.content or not msg.content.strip():
                # some models burn the whole budget on reasoning; retryable
                raise RuntimeError("empty content from model")
            text = phase1_genlib.clean_output(msg.content)
            ok, why = phase1_genlib.is_valid(text, job["domain"])
            u = r.usage
            rec = {
                "id": job["id"], "domain": job["domain"],
                "src_words": job["src_words"], "prompt": job["prompt"],
                "text": text, "ok": ok, "reason": why,
                "model": model_id, "slug": slug, "family": family,
                "attempt": attempt + 1, "ts": time.time(),
                "usage": {"prompt": getattr(u, "prompt_tokens", 0),
                          "completion": getattr(u, "completion_tokens", 0),
                          "total": getattr(u, "total_tokens", 0)},
            }
            async with lock:
                out_fh.write(json.dumps(rec) + "\n")
                out_fh.flush()
                counters["ok" if ok else "invalid"] += 1
                counters["done"] += 1
                counters["tok"] += rec["usage"]["total"]
                counters["ptok"] += rec["usage"]["prompt"]
                counters["ctok"] += rec["usage"]["completion"]
                if counters["done"] % 50 == 0:
                    print(f"  [{slug}] {counters['done']} done, "
                          f"{counters['ok']} ok, {counters['invalid']} invalid, "
                          f"{counters['err']} err, "
                          f"{counters['tok']/1e6:.2f}M tok", flush=True)
            return
        except Exception as e:
            if attempt == retries - 1:
                async with lock:
                    counters["err"] += 1
                    counters["done"] += 1
                    counters["fail_ids"].append(job["id"])
                print(f"  [{slug}] FAIL {job['id']}: {type(e).__name__}: {e}",
                      flush=True)
                return
            await asyncio.sleep(delay + random.random())
            delay = min(delay * 2, 30)


async def run_model(client, model_id, slug, family, jobs, args) -> dict:
    path = os.path.join(RAW_DIR, f"{slug}.jsonl")
    done = load_done(path)
    todo = [j for j in jobs if j["id"] not in done][:args.limit or None]
    print(f"[{slug}] jobs={len(jobs)} done={len(done)} todo={len(todo)} "
          f"concurrency={args.concurrency}", flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    counters = {"done": 0, "ok": 0, "invalid": 0, "err": 0, "tok": 0,
                "ptok": 0, "ctok": 0, "fail_ids": []}
    t0 = time.time()

    with open(path, "a") as fh:
        async def worker(job):
            async with sem:
                await one(client, model_id, slug, family, job, fh, lock,
                          args.retries, counters)
        await asyncio.gather(*(worker(j) for j in todo))

    dt = time.time() - t0
    print(f"[{slug}] DONE {counters['done']} in {dt:.0f}s, ok={counters['ok']} "
          f"invalid={counters['invalid']} err={counters['err']} "
          f"tok={counters['tok']/1e6:.2f}M", flush=True)
    return {"model": model_id, "slug": slug, "family": family,
            "todo": len(todo), **{k: v for k, v in counters.items()
                                  if k != "fail_ids"}}


async def run(args):
    os.environ.setdefault("SSL_CERT_FILE", CA)
    os.makedirs(RAW_DIR, exist_ok=True)
    client = AsyncOpenAI(base_url=BASE_URL, api_key=load_key(), timeout=300,
                         max_retries=0)
    jobs = build_jobs(args.n_per_domain)
    print(f"fixed job set: {len(jobs)} prompts "
          f"(essay={sum(j['domain']=='essay' for j in jobs)}, "
          f"casual={sum(j['domain']=='casual' for j in jobs)})", flush=True)

    models = MODELS
    if args.models:
        wanted = {s.strip() for s in args.models.split(",")}
        models = [m for m in MODELS if m[1] in wanted or m[0] in wanted]
        if not models:
            sys.exit(f"no models matched {wanted}")

    summaries = []
    for model_id, slug, family in models:
        summaries.append(await run_model(client, model_id, slug, family,
                                         jobs, args))

    print("\n=== SUMMARY ===")
    tok_all = 0
    for s in summaries:
        tok_all += s["tok"]
        print(f"{s['slug']:20s} ok={s['ok']:4d} invalid={s['invalid']:3d} "
              f"err={s['err']:3d} tok={s['tok']/1e6:.2f}M")
    print(f"TOTAL tokens: {tok_all/1e6:.2f}M")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-domain", type=int, default=170)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="cap todo jobs/model")
    ap.add_argument("--models", default="", help="comma-separated slugs")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
