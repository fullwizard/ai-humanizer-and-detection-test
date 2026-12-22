"""Generate the DeepSeek AI half of the dataset.

Content-paired: each AI text is generated from a paired human text (same
research / same premise) so the two classes share subjects.

Async, bounded concurrency, retries with backoff, resumable JSONL output
(append; ids already present are skipped). Run under tmux/background.

    python scripts/generate.py --n-sci 3000 --n-story 3000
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

MODEL = "[FW] DeepSeek 4.1 Flash - Fireworks"
BASE_URL = "https://router.rewis/v1"
SETTINGS = os.path.expanduser("~/.claude/settings.json")
CA = "/home/rewis/.local/share/caddy-ca/caddy-root.crt"


def load_key() -> str:
    with open(SETTINGS) as f:
        return json.load(f)["env"]["ANTHROPIC_AUTH_TOKEN"]


def build_paired_jobs(human_csv: str, n_sci: int, n_story: int) -> list:
    """Jobs conditioned on a paired human text (content-matched).

    Cycles through the human sources so we can over-generate past one job per
    human (some generations come back invalid or duplicate and are dropped).
    """
    import pandas as pd
    df = pd.read_csv(human_csv)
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
                    done.add(json.loads(line)["id"])
                except Exception:
                    continue
    return done


async def one(client, job, out_fh, lock, retries, counters, reasoning_effort=None):
    """Generate one text; append to JSONL on success."""
    delay = 1.0
    for attempt in range(retries):
        try:
            extra = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
            r = await client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": job["prompt"]}],
                max_tokens=8000, temperature=1.0, extra_body=extra)
            raw = r.choices[0].message.content
            text = genlib.clean_output(raw)
            ok, why = genlib.is_valid(text, job["domain"])
            u = r.usage
            rec = {
                "id": job["id"], "domain": job["domain"], "prompt": job["prompt"],
                "text": text, "ok": ok, "reason": why, "model": MODEL,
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
                    print(f"  {counters['done']} done, "
                          f"{counters['ok']} ok, {counters['invalid']} invalid, "
                          f"{counters['err']} err, {counters['tok']/1e6:.2f}M tok",
                          flush=True)
            return
        except Exception as e:
            if attempt == retries - 1:
                async with lock:
                    counters["err"] += 1
                    counters["done"] += 1
                print(f"  FAIL {job['id']}: {type(e).__name__}: {e}", flush=True)
                return
            await asyncio.sleep(delay + random.random())
            delay = min(delay * 2, 30)


async def run(args):
    os.environ.setdefault("SSL_CERT_FILE", CA)
    client = AsyncOpenAI(base_url=BASE_URL, api_key=load_key(), timeout=300,
                         max_retries=0)
    jobs = build_paired_jobs(args.pair, args.n_sci, args.n_story)
    if args.limit:
        jobs = jobs[:args.limit]
    done = load_done(args.out)
    todo = [j for j in jobs if j["id"] not in done]
    print(f"jobs={len(jobs)} done={len(done)} todo={len(todo)} "
          f"concurrency={args.concurrency}", flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    counters = {"done": 0, "ok": 0, "invalid": 0, "err": 0, "tok": 0}
    t0 = time.time()

    with open(args.out, "a") as fh:
        async def worker(job):
            async with sem:
                await one(client, job, fh, lock, args.retries, counters, args.reasoning)
        await asyncio.gather(*(worker(j) for j in todo))

    dt = time.time() - t0
    print(f"DONE {counters['done']} in {dt:.0f}s "
          f"({counters['done']/max(dt,1e-9):.2f}/s), ok={counters['ok']} "
          f"invalid={counters['invalid']} err={counters['err']} "
          f"tokens={counters['tok']/1e6:.2f}M", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/deepseek/raw_ai.jsonl")
    ap.add_argument("--pair", default="data/deepseek/human_5000.csv",
                    help="human CSV: condition each prompt on a paired human text")
    ap.add_argument("--n-sci", type=int, default=2500)
    ap.add_argument("--n-story", type=int, default=2500)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="cap jobs (pilot)")
    ap.add_argument("--reasoning", default="none", help="reasoning_effort (none|minimal|low|medium|high)")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
