#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir "$1"
for dtype in float32 float64; do
  for seed in 2026 2027 2028; do
    python campaign.py "$dtype" "$seed" 2049 257 256 255 1 > "$1/$dtype-$seed.jsonl"
  done
done
