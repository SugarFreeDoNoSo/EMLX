"""Validate raw runs and report individual and group-mean percentiles."""
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from rotation import GROUPS, SEEDS, digest, inputs


def rows(path):
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    for file in files:
        with file.open() as f:
            for line in f:
                yield json.loads(line)


def check_pairs(records):
    assert sorted(r["pair"] for r in records) == list(range(30))
    assert sorted(r["order"] for r in records) == ["AB"]*15 + ["BA"]*15
    for side in zip(*(r["samples"] for r in records), strict=True):
        assert len({v[0] for v in side}) == 1
        assert all(count >= 1 and total >= first > 0 for count, first, total in side)


def series(records, index, grouped):
    for row in records:
        count, first, total = row["samples"][index]
        yield (total / count if grouped else first) / 1e6


def summarize(records, grouped, n):
    check_pairs(records)
    a, b = [list(series(records, i, grouped)) for i in (0, 1)]
    result = dict(ratio=st.median(y/x for x, y in zip(a, b)))
    for i, values in enumerate((a, b)):
        label = "ab"[i]
        result[label+"_ms"] = st.median(values)
        result[label+"_p95_ms"] = sorted(values)[28]
        result[label+"_steps_s"] = n * 1000 / st.median(values)
        result[label+"_calls"] = records[0]["samples"][i][0] if grouped else 1
    return result


def group(path):
    cells = defaultdict(list)
    gates = set()
    for row in rows(path):
        if "errors" in row:
            key = row["n"], row["dtype"], row["seed"]
            assert digest(*inputs(*key)) == row["sha256"]
            gates.add(key)
        if "pair" in row:
            key = row["n"], row["dtype"], row["seed"]
            assert row["phase"] == "views" or key in gates
            cells[key + (row["phase"],)].append(row)
    return cells


def variability(data):
    buckets = defaultdict(list)
    for v in data:
        buckets[v["n"], v["dtype"], v["phase"], v["mode"]].append(v)
    for items in buckets.values():
        assert sorted(x["seed"] for x in items) == list(SEEDS)
        for side in ("a", "b"):
            meds = [x[side+"_ms"] for x in items]
            for x in items:
                x[side+"_spread"] = max(meds) / min(meds)
    return data


def timing(path):
    cells = group(path)
    data = []
    for (n, dtype, seed, phase), records in sorted(cells.items()):
        for mode in ("single", "mean"):
            metrics = summarize(records, mode == "mean", n)
            if phase == "views":
                del metrics["a_steps_s"], metrics["b_steps_s"]
            data.append(dict(n=n, dtype=dtype, seed=seed, phase=phase, mode=mode, **metrics))
    return variability(data)


def memory(path):
    cells = defaultdict(list)
    for row in rows(path):
        cells[row["backend"], row["n"], row["dtype"], row["seed"], row["phase"]].append(row)
    assert len(cells) == 216
    for (backend, n, dtype, seed, phase), items in sorted(cells.items()):
        yield dict(backend=backend, n=n, dtype=dtype, seed=seed, phase=phase, **rss_summary(items))


def rss_summary(items):
    assert sorted(r["repeat"] for r in items) == [0, 1, 2]
    detail = next(r for r in items if r["repeat"] == 0)
    result = {k: detail[k] for k in ("allocs", "requested", "live_peak", "input_bytes", "output_bytes")}
    for k in ("base_kib", "ready_kib", "before_peak_kib", "peak_kib"):
        result[k] = st.median(r[k] for r in items)
    result["delta_kib"] = st.median(r["peak_kib"]-r["base_kib"] for r in items)
    return result


def write(path, data):
    with path.open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        path = Path(arg)
        data = list(memory(path)) if path.name == "rss" else timing(path)
        write(path.with_suffix(".csv"), data)
        print(arg, len(data))
