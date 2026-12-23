#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir "$1"
for dtype in float64 float32; do
    pids=()
    for seed in 2026 2027 2028; do
        python -I protocol.py "$dtype" "$seed" > "$1/$dtype-$seed.jsonl" &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
done
