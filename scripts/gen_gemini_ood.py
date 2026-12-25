"""Generate Gemini AI mirrors of the sampled human docs (content-paired OOD eval).

- NEW prompt templates: deliberately different wording / structure requirements
  from scripts/genlib.compose_paired_prompt (the pipeline dimension is unseen too).
- Resumable: one JSONL per Gemini model, keyed by job_id.
- 8 concurrent workers; exponential backoff on 429/5xx/503.
"""
from __future__ import annotations

import json
import random
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENV = Path("/home/rewis/projects/ai-humanizer-and-detection-test/.env")
JOBS = REPO / "data" / "gemini_ood" / "jobs.json"
RAW = REPO / "data" / "gemini_ood" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

KEY = [l.split("=", 1)[1].strip() for l in ENV.read_text().splitlines()
       if l.startswith("GEMINI_API_KEY")][0]

WORKERS = 8
MAX_TRIES = 8

# --- NEW templates (cf. genlib.SCI_PAIR / STORY_PAIR: "Below is a ... write a NEW /
# DIFFERENT piece ... Requirements: ..." — none of that wording or structure here) ---
ESSAY_TEMPLATES = [
    ("Read this short piece written by a student:\n\n{src}\n\nA different student, "
     "who has never seen the first piece, has to hand in an essay of roughly 300 "
     "words on the same subject. Write that second student's essay: same topic, "
     "their own knowledge, examples and phrasing. Continuous prose, no title, no "
     "lists, no sign-off, and do not start with any preamble like 'Sure' or 'Here is'."),
    ("A class was set the topic discussed in the passage underneath. Your job is to "
     "write the essay another thoughtful person would hand in on that topic — the "
     "same subject matter, but your own words, your own structure and your own "
     "examples, close to 300 words. Plain paragraphs only; never quote or "
     "sentence-by-sentence rework the passage.\n\n{src}"),
    ("Below is a source passage, for background only. Ghost-write an original "
     "essay of about 300 words on the topic it covers. Learn the subject from it, "
     "then write as yourself: do not reuse its sentences, do not follow its "
     "paragraph order, and do not mention the source. Formal register, no "
     "headings, no bullet points.\n\n{src}"),
]

CASUAL_TEMPLATES = [
    ("Someone wrote the post below. Another regular person — never having read it — "
     "writes their own post about the same kind of thing. Write that second post: "
     "same general subject, different voice, different details, about 300 words. "
     "Casual, first person, contractions welcome. No usernames, no formatting, no "
     "title, and don't open with any preamble.\n\n{src}"),
    ("Imagine a friend of the person who wrote the following piece sitting down to "
     "give their own take on the same subject. Write what they'd write: chatty, "
     "informal, roughly 300 words, going off in its own direction on the specifics "
     "rather than copying the original's wording or order. Plain text only.\n\n{src}"),
    ("The text underneath covers a subject. Write an informal, conversational piece "
     "of around 300 words on that same subject as it comes up in your own life — "
     "your opinions, your little stories. Use the text only to know what the "
     "subject is; never reuse its sentences. No headings, no lists, no closing "
     "note.\n\n{src}"),
]

_word_variants = ["about 300 words", "roughly 300 words", "close to 300 words"]

lock = threading.Lock()


def build_prompt(job: dict) -> str:
    n = int(job["job_id"].split("-")[-1])
    if job["register"] == "essay":
        tpl = ESSAY_TEMPLATES[n % len(ESSAY_TEMPLATES)]
    else:
        tpl = CASUAL_TEMPLATES[n % len(CASUAL_TEMPLATES)]
    src = job["human"]["text"].strip()
    if len(src) > 2600:
        src = src[:2600].rsplit(".", 1)[0] + "."
    p = tpl.format(src=src)
    # light, deterministic variation of the length ask (not a structure requirement)
    w = _word_variants[n % len(_word_variants)]
    for a, b in (("about 300 words", w), ("roughly 300 words", w), ("close to 300 words", w)):
        p = p.replace(a, b)
    return p


def call_gemini(model: str, prompt: str) -> dict:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={KEY}"
    body = json.dumps({
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"maxOutputTokens": 8192, "temperature": 1.0},
    }).encode()
    delay = 5.0
    last = None
    for attempt in range(MAX_TRIES):
        try:
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.load(r)
            cand = d["candidates"][0]
            txt = "".join(p.get("text", "") for p in cand["content"]["parts"])
            return {"ok": True, "text": txt,
                    "finish": cand.get("finishReason", ""),
                    "usage": d.get("usageMetadata", {})}
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read()[:200]!r}"
            retry = e.code in (429, 500, 503, 504)
        except Exception as e:  # noqa: BLE001
            last = repr(e)[:300]
            retry = True
        if not retry or attempt == MAX_TRIES - 1:
            break
        time.sleep(min(delay, 60.0) + random.random())
        delay *= 2
    return {"ok": False, "error": last}


def out_path(model: str) -> Path:
    return RAW / f"{model}.jsonl"


def done_ids(model: str) -> set[str]:
    """Job ids that already produced a usable generation; failures are retried."""
    p = out_path(model)
    if not p.exists():
        return set()
    ids = set()
    for l in p.open(encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        if r.get("ok") and (r.get("generated") or "").strip():
            ids.add(r["job_id"])
    return ids


def append(model: str, rec: dict) -> None:
    with lock:
        with out_path(model).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_job(job: dict) -> None:
    model = job["model"]
    prompt = build_prompt(job)
    res = call_gemini(model, prompt)
    rec = {"job_id": job["job_id"], "register": job["register"], "model": model,
           "prompt": prompt, "human_id": job["human"]["id"],
           "human_source": job["human"]["source"],
           "generated": res.get("text"), "ok": res["ok"],
           "finish": res.get("finish", ""), "error": res.get("error")}
    append(model, rec)


def main() -> None:
    jobs = json.loads(JOBS.read_text())
    for model in sorted({j["model"] for j in jobs}):
        todo = [j for j in jobs if j["model"] == model and j["job_id"] not in done_ids(model)]
        n_done = len([j for j in jobs if j["model"] == model]) - len(todo)
        print(f"[{model}] {n_done} done, {len(todo)} to go", flush=True)
        if not todo:
            continue
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = [ex.submit(run_job, j) for j in todo]
            for i, f in enumerate(as_completed(futs), 1):
                f.result()
                if i % 20 == 0 or i == len(todo):
                    ok = sum(1 for _ in ())  # count from file instead
                    with out_path(model).open(encoding="utf-8") as fh:
                        n_ok = sum(1 for l in fh if json.loads(l)["ok"])
                    el = time.time() - t0
                    print(f"  {i}/{len(todo)} written ({n_ok} ok total, {el:.0f}s)", flush=True)
    print("all models complete", flush=True)


if __name__ == "__main__":
    main()
