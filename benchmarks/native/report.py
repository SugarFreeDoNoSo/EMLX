"""Rebuild the CSVs and a compact cross-seed summary from JSONL records."""
from pathlib import Path
from statistics import median

import analyze as a

TIMINGS = ("main", "repeat", "isolated", "compiled.jsonl", "compiled2.jsonl",
           "views.jsonl", "views2.jsonl")


def across(name, data):
    groups = a.defaultdict(list)
    for row in data:
        groups[row["n"], row["dtype"], row["phase"], row["mode"]].append(row)
    for (n, dtype, phase, mode), items in groups.items():
        fields = {key: median(row[key] for row in items)
                  for key in items[0] if key.endswith(("_ms", "_spread")) or key == "ratio"}
        unstable = max(fields["a_spread"], fields["b_spread"]) > 1.2
        yield dict(series=name, n=n, dtype=dtype, phase=phase, mode=mode,
                   unstable=unstable, **fields)


def verify(path, known):
    for row in a.rows(path):
        if "errors" not in row:
            continue
        assert set(row["errors"]) == set(a.GROUPS)
        key = row["n"], row["dtype"], row["seed"]
        assert known.setdefault(key, row["sha256"]) == row["sha256"]
        assert all(v[0] == 0 for v in row["errors"].values()), (path, key)


def rebuild():
    summary = []
    known = {}
    for name in TIMINGS:
        path = Path(name)
        verify(path, known)
        data = a.timing(path)
        a.write(path.with_suffix(".csv"), data)
        summary.extend(across(path.stem, data))
    a.write(Path("summary.csv"), summary)
    a.write(Path("rss.csv"), list(a.memory(Path("rss"))))


if __name__ == "__main__":
    rebuild()
