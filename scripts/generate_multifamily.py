"""Generate a MULTI-FAMILY AI-text dataset for the detection project.

Same pipeline as scripts/generate.py (async, bounded concurrency, retries with
backoff, resumable JSONL), but runs one model id per output file so we can train
on N-1 families and test on a held-out family.

Every model is run on the SAME fixed prompt set (content-paired: each prompt is
built from a paired human text via genlib.compose_paired_prompt), so the families
are matched on prompt/domain and differ only by generator.

Raw (resumable) output:
    data/multifamily/raw/<model_slug>.jsonl

    python scripts/generate_multifamily.py                 # all models
    python scripts/generate_multifamily.py --limit 4       # pilot: 4 jobs/model
    python scripts/generate_multifamily.py --models claude-sonnet-5
"""
import argparse
import asyncio
import json
import os
import random
import sys
import time

from openai import AsyncOpenAI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import genlib  # noqa: E402

BASE_URL = "https://router.rewis/v1"
SETTINGS = os.path.expanduser("~/.claude/settings.json")
CA = "/home/rewis/.local/share/caddy-ca/caddy-root.crt"
PAIR_CSV = "data/deepseek/human_5000.csv"
RAW_DIR = "data/multifamily/raw"

# (model_id on the router, file slug, family/lab label)
MODELS = [
    ("[AN] Claude Sonnet 5 - Anthropic",        "claude-sonnet-5",     "anthropic"),
    ("[GH] gpt-4o - GitHub Copilot",            "gpt-4o",              "openai"),
    ("[ZAI] GLM 4.6 - Z.AI",                    "glm-4.6",             "zhipu"),
    ("[FW] Qwen 3.8 Max - Fireworks",           "qwen-3.8-max",        "alibaba"),
    ("[FW] Kimi K3 - Fireworks",                "kimi-k3",             "moonshot"),
    ("[FW] MiniMax M3 - Fireworks",             "minimax-m3",          "minimax"),
    ("[FW] Nemotron 3 Ultra NVFP4 - Fireworks", "nemotron-3-ultra",    "nvidia"),
    ("[FW] DeepSeek 4.1 Flash - Fireworks",     "deepseek-4.1-flash",  "deepseek"),
]


def load_key() -> str:
    with open(SETTINGS) as f:
        return json.load(f)["env"]["ANTHROPIC_AUTH_TOKEN"]


def build_jobs(n_sci: int, n_story: int) -> list:
    """Fixed, model-independent job list (identical prompts for every model).

    Prompts are deterministic given (domain, index) + the paired human text, so
    every model sees exactly the same jobs in the same order.
    """
    import pandas as pd
    df = pd.read_csv(PAIR_CSV)
    sci_src = [t for t, s in zip(df["text"], df["source"]) if "abstract" in str(s)]
    sto_src = [t for t, s in zip(df["text"], df["source"]) if "abstract" not in str(s)]
    sci = [{"id": f"sci-{i:05d}", "domain": "sci",
            "prompt": genlib.compose_paired_prompt(sci_src[i % len(sci_src)], "sci", i)}
           for i in range(n_sci)]
    sto = [{"id": f"story-{i:05d}", "domain": "story",
            "prompt": genlib.compose_paired_prompt(sto_src[i % len(sto_src)], "story", i)}
           for i in range(n_story)]
    out = []
    for a, b in zip(sci, sto):
        out.append(a)
        out.append(b)
    out.extend(sci[len(sto):])
    out.extend(sto[len(sci):])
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
              counters, reasoning_effort=None):
    delay = 1.0
    for attempt in range(retries):
        try:
            extra = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
            r = await client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": job["prompt"]}],
                max_tokens=8000, temperature=1.0, extra_body=extra)
            msg = r.choices[0].message
            raw = msg.content
            text = genlib.clean_output(raw)
            ok, why = genlib.is_valid(text, job["domain"])
            u = r.usage
            rec = {
                "id": job["id"], "domain": job["domain"], "prompt": job["prompt"],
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
                if counters["done"] % 25 == 0:
                    print(f"  [{slug}] {counters['done']} done, "
                          f"{counters['ok']} ok, {counters['invalid']} invalid, "
                          f"{counters['err']} err, {counters['tok']/1e6:.2f}M tok",
                          flush=True)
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
    todo = [j for j in jobs if j["id"] not in done]
    print(f"[{slug}] jobs={len(jobs)} done={len(done)} todo={len(todo)} "
          f"concurrency={args.concurrency}", flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    counters = {"done": 0, "ok": 0, "invalid": 0, "err": 0, "tok": 0,
                "fail_ids": []}
    t0 = time.time()

    with open(path, "a") as fh:
        async def worker(job):
            async with sem:
                await one(client, model_id, slug, family, job, fh, lock,
                          args.retries, counters, args.reasoning)
        await asyncio.gather(*(worker(j) for j in todo))

    dt = time.time() - t0
    print(f"[{slug}] DONE {counters['done']} in {dt:.0f}s, ok={counters['ok']} "
          f"invalid={counters['invalid']} err={counters['err']} "
          f"tokens={counters['tok']/1e6:.2f}M", flush=True)
    return {"model": model_id, "slug": slug, "family": family,
            "todo": len(todo), **{k: v for k, v in counters.items()
                                  if k != "fail_ids"}}


async def run(args):
    os.environ.setdefault("SSL_CERT_FILE", CA)
    client = AsyncOpenAI(base_url=BASE_URL, api_key=load_key(), timeout=300,
                         max_retries=0)
    jobs = build_jobs(args.n_sci, args.n_story)
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"fixed job set: {len(jobs)} prompts "
          f"(sci={sum(j['domain']=='sci' for j in jobs)}, "
          f"story={sum(j['domain']=='story' for j in jobs)})", flush=True)

    models = MODELS
    if args.models:
        wanted = {s.strip() for s in args.models.split(",")}
        models = [m for m in MODELS if m[1] in wanted or m[0] in wanted]
        if not models:
            sys.exit(f"no models matched {wanted}")

    summaries = []
    for model_id, slug, family in models:
        summaries.append(await run_model(client, model_id, slug, family, jobs, args))

    print("\n=== SUMMARY ===")
    for s in summaries:
        print(f"{s['slug']:20s} ok={s['ok']:4d} invalid={s['invalid']:3d} "
              f"err={s['err']:3d} tok={s['tok']/1e6:.2f}M")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sci", type=int, default=125)
    ap.add_argument("--n-story", type=int, default=125)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="cap jobs (pilot)")
    ap.add_argument("--models", default="", help="comma-separated slugs to run")
    ap.add_argument("--reasoning", default="none",
                    help="reasoning_effort (none|minimal|low|medium|high)")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
