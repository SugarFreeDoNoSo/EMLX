"""Check the archived T grid and regenerate one summary row per seed and fixture."""
import csv
import itertools
import json
from pathlib import Path
from statistics import median


def record(row):
    ns = row["ns"]
    assert len(ns) == 30 and sorted(t[0] for t in ns) == [0]*15+[1]*15
    assert set(row["checkpoints"]) == {"0", "1", "10", "100"}
    assert set(row["G"]) == {"H", "dx", "dh0", "dtau", "domega"}
    eps = 1e-8 if row["dtype"] == "float64" else 1e-3
    assert all(0 <= d <= eps for d in row["max_abs"])
    result = dict(dtype=row["dtype"], seed=row["seed"], shape="x".join(map(str, row["shape"])))
    for index, name in enumerate(("wheel", "torch")):
        result[name+"_v0"] = row["checkpoints"]["0"][index][-1]
        result[name+"_v100"] = row["checkpoints"]["100"][index][-1]
        times = sorted(t[index+1]/1e6 for t in ns)
        result[name+"_median_ms"] = median(times)
        result[name+"_p95_ms"] = times[28]
    return result


def report():
    rows = [json.loads(line) for f in sorted(Path("results").glob("*.jsonl"))
            for line in f.read_text().splitlines()]
    data = [record(row) for row in rows]
    expected = set(itertools.product(("float32", "float64"), range(2026, 2029),
                                    ("1x1x257", "1x1x2049", "4x32x257", "1x128x257")))
    assert len(data) == len(expected)
    assert {(r["dtype"], r["seed"], r["shape"]) for r in data} == expected
    with open("summary.csv", "w") as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    report()
