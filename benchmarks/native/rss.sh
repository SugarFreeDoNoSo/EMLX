#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir "$1"
for backend in rust eager; do
  for seed in 2026 2027 2028; do
    python memory.py "$backend" "$seed" > "$1/$backend-$seed.jsonl"
  done
done
