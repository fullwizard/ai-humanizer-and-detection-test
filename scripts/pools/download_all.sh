#!/usr/bin/env bash
# Download all pre-LLM human-text pool raw sources.
# Run from the repo root: bash scripts/pools/download_all.sh
set -uo pipefail
cd "$(dirname "$0")/../.."  # repo root
DL="curl -sfL --retry 3 --retry-delay 10 -C -"
GUT="https://huggingface.co/datasets/sedthh/gutenberg_english/resolve/main/data"

log() { echo "[$(date -u +%H:%M:%S)] $*"; }

# --- Project Gutenberg (literary) ---
# sedthh/gutenberg_english parquet shards: 48,284 public-domain books.
# We only need 9 shards (~9k books) for 20-50k passages.
# Filenames carry content hashes, so resolve them from the HF API.
mkdir -p data/pools/literary/raw
curl -sfL -m 60 "https://huggingface.co/api/datasets/sedthh/gutenberg_english/tree/main/data" \
  | python3 -c "
import json, sys
for f in json.load(sys.stdin):
    p = f['path']
    if '/train-0000' in p and p[15] in '012345678':
        print('https://huggingface.co/datasets/sedthh/gutenberg_english/resolve/main/' + p)
" | while read -r url; do
  out="data/pools/literary/raw/$(basename "$url")"
  [ -s "$out" ] || { log "gutenberg $(basename "$url")"; \
    curl -sfL --retry 3 --retry-delay 10 -o "$out" "$url"; }
done
log "gutenberg done"

# --- arXiv (academic) ---
mkdir -p data/pools/academic/raw
if [ ! -s data/pools/academic/raw/arxiv-dataset.zip ]; then
  log "arxiv-dataset.zip (~4.5 GB)"
  $DL -o data/pools/academic/raw/arxiv-dataset.zip \
    "https://s3.amazonaws.com/datasets.huggingface.co/scientific_papers/1.1.1/arxiv-dataset.zip"
fi
log "arxiv done"

# --- Reddit (casual_messy) ---
# webis-tldr-2020 on Zenodo is gone (record 4116799 is a 410 tombstone), so
# use Webis-TLDR-17: same lineage, published 2017 (even safer). The identical
# zip is mirrored on HF (`webis/tldr-17`), whose CDN is much faster than
# Zenodo's — mirror verified byte-size-identical (3,141,854,161 bytes).
mkdir -p data/pools/casual_messy/raw
if [ ! -s data/pools/casual_messy/raw/corpus-webis-tldr-17.zip ]; then
  log "corpus-webis-tldr-17.zip (3.14 GB, HF mirror of Zenodo 1043504)"
  $DL -o data/pools/casual_messy/raw/corpus-webis-tldr-17.zip \
    "https://huggingface.co/datasets/webis/tldr-17/resolve/main/data/corpus-webis-tldr-17.zip"
fi
log "tldr done"

# --- Stack Exchange (qa_technical) ---
mkdir -p data/pools/qa_technical/raw
for site in english history philosophy physics literature skeptics; do
  f="data/pools/qa_technical/raw/$site.stackexchange.com.7z"
  if [ ! -s "$f" ]; then
    log "stackexchange $site"
    $DL -o "$f" "https://archive.org/download/stackexchange/$site.stackexchange.com.7z"
  fi
done
log "stackexchange done"

# --- C4 (web_misc) ---
mkdir -p data/pools/web_misc/raw
for i in 00000 00001; do
  f="data/pools/web_misc/raw/c4-train.$i-of-01024.json.gz"
  if [ ! -s "$f" ]; then
    log "c4 shard $i"
    $DL -o "$f" "https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-train.$i-of-01024.json.gz"
  fi
done
log "c4 done"

# --- Wikipedia 2022-03-01 snapshot (encyclopedic) ---
# Internet Archive item "enwiki-20220301": full pages-articles-multistream dump.
mkdir -p data/pools/encyclopedic/raw
python3 - <<'EOF'
import json, subprocess, os, sys
meta = json.load(os.popen("curl -sfL -m 60 https://archive.org/metadata/enwiki-20220301"))
files = [f for f in meta["files"]
         if "pages-articles-multistream" in f["name"] and f["name"].endswith(".bz2")
         and "index" not in f["name"]]
files.sort(key=lambda f: f["name"])          # page-id order
pick = files[3:17]                            # 14 mid-list files, dense articles
server = "https://archive.org/download/enwiki-20220301"
for f in pick:
    out = "data/pools/encyclopedic/raw/" + f["name"]
    if os.path.exists(out) and os.path.getsize(out) == int(f["size"]):
        continue
    print("wiki:", f["name"], round(int(f["size"]) / 1e6, 1), "MB", flush=True)
    for attempt in range(3):
        r = subprocess.run(["curl", "-sfL", "--retry", "3", "-C", "-", "-o", out,
                            f"{server}/{f['name']}"])
        if r.returncode == 0 and os.path.getsize(out) == int(f["size"]):
            break
        print("  retry", attempt, flush=True)
    else:
        sys.exit(1)
EOF
log "wikipedia done"
log "ALL DOWNLOADS COMPLETE"
