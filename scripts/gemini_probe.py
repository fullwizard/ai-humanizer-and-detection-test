"""One-shot probe: which Gemini models respond, and at what pace."""
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENV = Path("/home/rewis/projects/ai-humanizer-and-detection-test/.env")
key = [
    l.split("=", 1)[1].strip()
    for l in ENV.read_text().splitlines()
    if l.startswith("GEMINI_API_KEY")
][0]

PROMPT = "Reply with exactly: OK"

for model in ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-pro-preview"]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    body = json.dumps({"contents": [{"parts": [{"text": PROMPT}]}]}).encode()
    t0 = time.time()
    try:
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            d = json.load(r)
        txt = d["candidates"][0]["content"]["parts"][0].get("text", "")[:80]
        print(f"{model}: OK ({time.time()-t0:.1f}s) -> {txt!r}", flush=True)
    except urllib.error.HTTPError as e:
        print(f"{model}: HTTP {e.code} {e.read()[:300]!r}", flush=True)
    except Exception as e:
        print(f"{model}: ERR {e!r}", flush=True)
