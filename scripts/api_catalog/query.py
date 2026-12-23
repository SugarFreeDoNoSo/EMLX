"""Search the frozen Python catalog with the standard library."""
import argparse
import csv
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]/"docs/api"
LIBS = ("numpy", "scipy", "torch")


def read(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as file:
        yield from csv.DictReader(file)


def matches(item, args):
    return (item["name"].startswith(args.prefix)
            and (not args.category or item["category"] == args.category)
            and (not args.status or item["status"] == args.status)
            and (not args.unique or item["counted"] == "1"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", nargs="?", default="")
    parser.add_argument("--library", choices=LIBS)
    parser.add_argument("--category")
    parser.add_argument("--status")
    parser.add_argument("--unique", action="store_true")
    parser.add_argument("--aliases", action="store_true")
    args = parser.parse_args()
    for lib in LIBS:
        if args.library and lib != args.library:
            continue
        items = list(read(ROOT/(lib+".csv.gz")))
        for item in select(items, args):
            print(json.dumps(item, ensure_ascii=False))


def select(items, args):
    if args.aliases:
        keys = {i["canonical"] for i in items if i["name"] == args.prefix}
        return (i for i in items if i["canonical"] in keys)
    return (i for i in items if matches(i, args))


if __name__ == "__main__":
    main()
