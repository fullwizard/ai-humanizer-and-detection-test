#!/usr/bin/env bash
# Download 9 Project Gutenberg parquet shards from sedthh/gutenberg_english.
# Filenames carry content hashes, so they are resolved from the HF API.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p data/pools/literary/raw
curl -sfL -m 60 "https://huggingface.co/api/datasets/sedthh/gutenberg_english/tree/main/data" \
  | python3 -c "
import json, sys
fs = json.load(sys.stdin)
for f in fs:
    if '/train-0000' in f['path'] and f['path'][15] in '012345678':
        print('https://huggingface.co/datasets/sedthh/gutenberg_english/resolve/main' + f['path'])
" | while read -r url; do
  out="data/pools/literary/raw/$(basename "$url")"
  if [ ! -s "$out" ]; then
    echo "[$(date -u +%H:%M:%S)] $(basename "$url")"
    for attempt in 1 2 3 4 5; do
      if curl -sfL --retry 3 --retry-delay 10 -o "$out" "$url"; then
        break
      fi
      echo "  attempt $attempt failed (rc=$?); sleeping 30"
      sleep 30
    done
    [ -s "$out" ] || { echo "FATAL: could not download $url"; exit 1; }
  fi
done
echo "gutenberg download complete"
