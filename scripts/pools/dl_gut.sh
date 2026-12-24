#!/usr/bin/env bash
# Sequential download of the 9 pre-selected Gutenberg parquet shards.
set -uo pipefail
cd "$(dirname "$0")/../.."
while read -r url; do
  out="data/pools/literary/raw/$(basename "$url")"
  if [ -s "$out" ]; then continue; fi
  echo "[$(date -u +%H:%M:%S)] $(basename "$url")"
  curl -sfL --retry 5 --retry-delay 15 -o "$out" "$url"
  rc=$?
  echo "  rc=$rc size=$(stat -c%s "$out" 2>/dev/null || echo missing)"
done < data/pools/literary/raw/urls.txt
echo "GUTENBERG_DL_DONE"
