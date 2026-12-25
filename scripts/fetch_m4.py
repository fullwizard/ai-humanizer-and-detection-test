#!/usr/bin/env python
"""Re-download the M4 English-domain jsonl files (227 MB, free, ungated).

URLs match data/phase0/m4/manifest.json on the frozen Phase-0 branch.
"""
import concurrent.futures
import json
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "phase0" / "m4" / "raw"
FILES = [
    "arxiv_chatGPT", "arxiv_davinci", "reddit_chatGPT", "reddit_davinci",
    "reddit_flant5", "wikipedia_chatgpt", "wikipedia_davinci",
    "wikihow_chatGPT", "wikihow_davinci", "wikihow_bloomz",
    "peerread_chatgpt",
]
BASE = "https://raw.githubusercontent.com/mbzuai-nlp/M4/main/data/{}.jsonl"


def fetch(name: str) -> str:
    dest = OUT / f"{name}.jsonl"
    if dest.exists() and dest.stat().st_size > 1000:
        return f"{name}: already present"
    urllib.request.urlretrieve(BASE.format(name), dest)
    return f"{name}: {dest.stat().st_size} bytes"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        for line in ex.map(fetch, FILES):
            print(line, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
