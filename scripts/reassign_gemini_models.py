"""Reassign model split: keep flash for jobs that already succeeded (plus a small
top-up to ~60), move everything else to flash-lite (higher free-tier RPM)."""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
JOBS = REPO / "data" / "gemini_ood" / "jobs.json"
RAW = REPO / "data" / "gemini_ood" / "raw"

FLASH_TARGET = 60

jobs = json.loads(JOBS.read_text())
ok_flash: set[str] = set()
p = RAW / "gemini-3.5-flash.jsonl"
if p.exists():
    for l in p.open(encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            if r.get("ok") and (r.get("generated") or "").strip():
                ok_flash.add(r["job_id"])

pending_flash = [j["job_id"] for j in jobs if j["model"] == "gemini-3.5-flash"]
top_up = [j for j in pending_flash if j not in ok_flash][: max(0, FLASH_TARGET - len(ok_flash))]
reassign = {jid: "gemini-3.5-flash-lite"
            for jid in pending_flash if jid not in ok_flash and jid not in set(top_up)}
print(f"flash: {len(ok_flash)} already ok, +{len(top_up)} top-up, "
      f"{len(reassign)} moved to flash-lite")

for j in jobs:
    if j["job_id"] in reassign:
        j["model"] = "gemini-3.5-flash-lite"

JOBS.write_text(json.dumps(jobs, indent=1))
from collections import Counter
print(Counter(j["model"] for j in jobs))
