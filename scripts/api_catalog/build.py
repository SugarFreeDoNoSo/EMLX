"""Rebuild catalog and summary tables. Use the isolated pinned reference environment."""
import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from io import StringIO

from sources import collect, MISSING, SOURCES
from policy import classify, EXTRA, groups, kind, links, mapping, scope

OUT = Path(__file__).resolve().parents[2]/"docs/api"
COUNTED = ("documented", "supplement")


def save(path, data):
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    raw = buffer.getvalue().encode()
    path.write_bytes(gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw)


def catalog(lib, cache):
    entries, objects, audit = collect(lib, cache)
    kinds = {n: kind(role, objects[n]) for n, (role, _) in entries.items()}
    scopes = {n: scope(lib, n, entry[0], kinds[n]) for n, entry in entries.items()}
    edges = list(links(entries, objects, kinds))
    names = groups(entries, edges, scopes)
    counts = Counter(names.values())
    rows = []
    for n, (role, url) in sorted(entries.items()):
        key = names[n]
        phase, category = classify(key)
        audience = scopes[n]
        status, target, reason, evidence = mapping(key, audience, phase, n)
        rows.append(dict(library=lib, version=SOURCES[lib][0], name=n, kind=kinds[n],
                         origin="runtime" if role in EXTRA else "sphinx", role=role,
                         source=url or f"wheel:{lib}=={SOURCES[lib][0]}#{n}",
                         resolved=int(objects[n] is not MISSING), scope=audience,
                         canonical=key, aliases=counts[key]-1,
                         counted=int(n == key and audience in COUNTED),
                         category=category, phase=phase, milestone="../../ROADMAP.md#"+phase.lower(),
                         status=status, equivalent=target, reason=reason, evidence=evidence,
                         api="unverified", precision="unverified",
                         backend="unverified", performance="unverified"))
    relations = [dict(library=lib, name=n, other=other, basis=b) for n, other, b in edges]
    return rows, relations, audit


def summarize(rows):
    buckets = defaultdict(Counter)
    for row in rows:
        for category in ("ALL", row["category"]):
            stats = buckets[row["library"], category]
            stats[row["scope"]] += 1
            if int(row["counted"]):
                stats["unique"] += 1
                stats["doc_unique"] += row["scope"] == "documented"
                stats["missing"] += 1-int(row["resolved"])
                stats[row["status"]] += 1
    return [metrics(lib, category, stats) for (lib, category), stats in sorted(buckets.items())]


def metrics(lib, category, s):
    fields = ("documented", "supplement", "context", "internal", "foreign",
              "doc_unique", "unique", "missing", "implementada", "parcial", "pendiente")
    return dict(library=lib, category=category, **{k: s[k] for k in fields},
                coverage=f'{s["implementada"]}/{s["unique"]}' if s["unique"] else "n/a")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    audit, rows, aliases = {}, [], []
    for lib in SOURCES:
        items, relations, audit[lib] = catalog(lib, args.cache)
        rows.extend(items)
        aliases.extend(relations)
        save(args.out/(lib+".csv.gz"), items)
        print(lib, len(items), len(relations))
    save(args.out/"aliases.csv.gz", aliases)
    save(args.out/"metrics.csv", summarize(rows))
    (args.out/"sources.json").write_text(json.dumps(audit, sort_keys=True, indent=2)+"\n")


if __name__ == "__main__":
    main()
