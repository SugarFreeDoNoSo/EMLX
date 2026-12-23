#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=$1
mkdir "$out"
cpu=0
pids=()
for dtype in float32 float64; do
  for seed in 2026 2027 2028; do
    taskset -c "$cpu" python campaign.py "$dtype" "$seed" "${@:2}" > "$out/$dtype-$seed.jsonl" &
    pids+=("$!")
    cpu=$((cpu+1))
  done
done
for pid in "${pids[@]}"; do wait "$pid"; done
