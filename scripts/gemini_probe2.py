"""Probe 2: flash with thinking disabled; retry pro once; list models."""
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

ENV = Path("/home/rewis/projects/ai-humanizer-and-detection-test/.env")
key = [
    l.split("=", 1)[1].strip()
    for l in ENV.read_text().splitlines()
    if l.startswith("GEMINI_API_KEY")
][0]


def call(model, prompt, gen=None, timeout=120):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    body = {"contents": [{"parts": [{"text": prompt}]}]}
    if gen:
        body["generationConfig"] = gen
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    txt = d["candidates"][0]["content"]["parts"][0].get("text", "")
    return txt, time.time() - t0


gen0 = {"thinkingConfig": {"thinkingBudget": 0}}
for model, gen in [("gemini-3.5-flash", gen0),
                   ("gemini-3.5-flash", None),
                   ("gemini-3.5-flash-lite", gen0)]:
    try:
        txt, dt = call(model, "Write one 40-word paragraph about why rivers flood.", gen)
        print(f"{model} gen={gen is not None}: {dt:.1f}s len={len(txt)}", flush=True)
    except urllib.error.HTTPError as e:
        print(f"{model} gen={gen is not None}: HTTP {e.code} {e.read()[:200]!r}", flush=True)
    time.sleep(2)

try:
    txt, dt = call("gemini-3.1-pro-preview", "Reply with exactly: OK", gen0)
    print(f"pro: {dt:.1f}s -> {txt[:40]!r}", flush=True)
except urllib.error.HTTPError as e:
    print(f"pro: HTTP {e.code} {e.read()[:200]!r}", flush=True)
except Exception as e:
    print(f"pro: ERR {e!r}", flush=True)
