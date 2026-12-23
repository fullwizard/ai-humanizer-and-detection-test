"""Humanize the AI half of the multi-family dataset with the blader/humanizer skill.

Reads the AI rows (``type`` 1) of ``data/multifamily/dataset.csv`` and rewrites
each one so it reads like a human wrote it, using ``[FW] DeepSeek 4.1 Flash -
Fireworks`` via the router. The instruction prompt is the Humanizer skill's
``SKILL.md`` (https://github.com/blader/humanizer), stored at
``data/multifamily-humanized/humanizer_SKILL.md``; the AI text is the input.

Adapted from the DeepSeek pipeline (branch ``humanized-dataset``,
``scripts/humanize.py``); the difference is that this reads the multi-family
dataset and records ``model``/``domain`` alongside each rewrite so the assembled
set can tag humanized rows per model.

Async, bounded concurrency, retries with backoff, resumable JSONL output
(append; ids that already have a valid result are skipped, so a re-run retries
only the failures). Mirrors ``scripts/generate.py``.

    python scripts/humanize.py                      # all AI rows
    python scripts/humanize.py --limit 20           # pilot
    python scripts/humanize.py                      # re-run to fix failures
"""
import argparse
import asyncio
import json
import os
import random
import re
import sys
import time

from openai import AsyncOpenAI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import genlib  # noqa: E402

MODEL = "[FW] DeepSeek 4.1 Flash - Fireworks"
BASE_URL = "https://router.rewis/v1"
SETTINGS = os.path.expanduser("~/.claude/settings.json")
CA = "/home/rewis/.local/share/caddy-ca/caddy-root.crt"

# Operator note appended after the skill text: keeps the model on task and
# suppresses preambles/quotes/markdown around the rewrite.
OPERATOR = (
    "\n\n---\n\n"
    "Apply the Humanizer skill above to the text the user sends. Rewrite it so "
    "it reads like a human wrote it, keeping the meaning, facts, numbers, names, "
    "citations, and the writer's conclusion intact. Return only the rewritten "
    "text: no preamble, no explanation, no surrounding quotation marks, and no "
    "markdown headings or bold."
)

REFUSAL_RE = re.compile(
    r"^\s*(i'?m sorry|i apologi|i can'?t|i cannot|as an ai|i'?m unable|"
    r"sure[,!]|certainly[,!]|here('?s| is)|of course[,!])",
    re.I,
)
# The source texts are English; reject a rewrite that drifts into another
# script (CJK punctuation/ideographs, kana, hangul, Cyrillic).
NON_LATIN_RE = re.compile(
    "[　-〿぀-ヿ㐀-䶿一-鿿"
    "가-힯Ѐ-ӿ]")


def load_key() -> str:
    with open(SETTINGS) as f:
        return json.load(f)["env"]["ANTHROPIC_AUTH_TOKEN"]


def load_skill(path: str) -> str:
    with open(path) as f:
        return f.read().strip()


def build_jobs(dataset_csv: str, skill: str, limit: int = 0) -> list:
    """One job per AI row (type 1), in dataset order, with a stable id."""
    import pandas as pd
    df = pd.read_csv(dataset_csv)
    ai = df[df["type"] == 1].reset_index(drop=True)
    if limit:
        ai = ai.iloc[:limit]
    jobs = []
    for i, row in ai.iterrows():
        jobs.append({
            "id": f"ai-{i:05d}",
            "source": str(row["source"]),
            "model": str(row["model"]),
            "domain": str(row["domain"]),
            "original": str(row["text"]).strip(),
            "messages": [
                {"role": "system", "content": skill + OPERATOR},
                {"role": "user", "content": str(row["text"]).strip()},
            ],
        })
    return jobs


def is_valid_humanized(text: str) -> tuple[bool, str]:
    """Drop empty / refusal / truncated / wildly off-length rewrites."""
    if text is None or not str(text).strip():
        return False, "empty"
    t = str(text).strip()
    if REFUSAL_RE.match(t):
        return False, "refusal"
    if NON_LATIN_RE.search(t):
        return False, "non_english"
    if not re.search(r"[.!?\"'”’)]\s*$", t):
        return False, "truncated"
    wc = genlib.word_count(t)
    if wc < 15:
        return False, "too_short"
    if wc > 1200:
        return False, "too_long"
    return True, "ok"


def load_done(path: str) -> set:
    """Ids that already have at least one valid (ok) result."""
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if rec.get("ok"):
                    done.add(rec["id"])
    return done


def unchanged_ids(path: str) -> set:
    """Ids whose latest valid rewrite equals the original (normalised)."""
    latest = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if rec.get("ok"):
                    latest[rec["id"]] = rec
    out = set()
    for rid, rec in latest.items():
        if genlib.norm(rec["humanized"]) == genlib.norm(rec["original"]):
            out.add(rid)
    return out


async def one(client, job, out_fh, lock, retries, counters, reasoning_effort=None):
    delay = 1.0
    for attempt in range(retries):
        try:
            extra = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
            r = await client.chat.completions.create(
                model=MODEL, messages=job["messages"],
                max_tokens=4000, temperature=1.0, extra_body=extra)
            raw = r.choices[0].message.content
            text = genlib.clean_output(raw)
            ok, why = is_valid_humanized(text)
            u = r.usage
            rec = {
                "id": job["id"], "source": job["source"],
                "model": job["model"], "domain": job["domain"],
                "original": job["original"], "humanized": text,
                "ok": ok, "reason": why, "model_id": MODEL,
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
                    print(f"  {counters['done']} done, {counters['ok']} ok, "
                          f"{counters['invalid']} invalid, {counters['err']} err, "
                          f"{counters['tok']/1e6:.2f}M tok", flush=True)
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
    skill = load_skill(args.skill)
    jobs = build_jobs(args.dataset, skill, args.limit)
    done = load_done(args.out)
    if args.redo_unchanged:
        redo = unchanged_ids(args.out)
        done -= redo
        print(f"redo-unchanged: retrying {len(redo)} rows returned verbatim",
              flush=True)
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
    ap.add_argument("--dataset", default="data/multifamily/dataset.csv")
    ap.add_argument("--skill",
                    default="data/multifamily-humanized/humanizer_SKILL.md")
    ap.add_argument("--out",
                    default="data/multifamily-humanized/raw_humanized.jsonl")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="cap jobs (pilot)")
    ap.add_argument("--redo-unchanged", action="store_true",
                    help="retry rows whose rewrite came back identical")
    ap.add_argument("--reasoning", default="none",
                    help="reasoning_effort (none|minimal|low|medium|high)")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
