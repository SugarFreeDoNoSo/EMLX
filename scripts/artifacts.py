"""Collect tested files or verify an existing set offline. Requires Python 3.12."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tomllib

from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "openspec/changes/add-cpu-sgd/matrix.json"
PACKAGE = ROOT / "crates/emlx-python/Cargo.toml"
VERSION = str(Version(tomllib.loads(PACKAGE.read_text())["package"]["version"]))
PREFIX = f"eml_recurrence-{VERSION}"
SDIST = PREFIX + ".tar.gz"
MANIFEST = "manifest.json"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def targets():
    matrix = json.loads(MATRIX.read_text())
    result = {}
    for runner, _, platform, _ in matrix["platforms"]:
        for python in matrix["numpy_by_cpython"]:
            tag = "cp" + python.replace(".", "")
            result[f"tested-{runner}-{python}"] = f"{PREFIX}-{tag}-{tag}-{platform}.whl"
    require(len(result) == len(set(result.values())) == 20, "matrix drift")
    return result


def exact(directory, names, folders=False):
    require(directory.is_dir() and not directory.is_symlink(), str(directory))
    require({p.name for p in directory.iterdir()} == set(names), f"unexpected set in {directory}")
    for child in directory.iterdir():
        valid = child.is_dir() if folders else child.is_file()
        require(valid and not child.is_symlink(), str(child))


def record(path):
    return {"filename": path.name, "size": path.stat().st_size, "sha256": digest(path)}


def manifest(directory, sha):
    require(re.fullmatch("[0-9a-f]{40}", sha), "invalid source SHA")
    names = sorted([SDIST, *targets().values()])
    data = dict(source_sha=sha, matrix_sha256=digest(MATRIX), version=VERSION,
                project="eml-recurrence", files=[record(directory / name) for name in names])
    return (json.dumps(data, sort_keys=True, indent=2) + "\n").encode()


def collect(incoming, output, sha, source_digest):
    cells = targets()
    exact(incoming, ["canonical", *cells], folders=True)
    source = incoming / "canonical"
    exact(source, [SDIST])
    require(digest(source / SDIST) == source_digest, "canonical digest")
    files = [source / SDIST]
    for cell, name in cells.items():
        folder = incoming / cell
        exact(folder, [name, "receipt.txt"])
        receipt = (folder / "receipt.txt").read_text().splitlines()
        require(receipt == [sha, source_digest, digest(folder / name)], cell)
        files.append(folder / name)
    output.mkdir()
    for path in files:
        shutil.copyfile(path, output / path.name)
        require(digest(path) == digest(output / path.name), path.name)
    (output / MANIFEST).write_bytes(manifest(output, sha))
    return digest(output / MANIFEST)


def check_index(data, index):
    info = index["info"]
    require(info["name"] == data["project"] and info["version"] == VERSION, "wrong release")
    entries = []
    for item in index["urls"]:
        require(item["yanked"] is False, "yanked file")
        entries.append(dict(filename=item["filename"], size=item["size"],
                            sha256=item["digests"]["sha256"]))
    require(sorted(entries, key=lambda row: row["filename"]) == data["files"], "staging mismatch")


def verify(directory, sha, trusted_digest, staging=None):
    exact(directory, [MANIFEST, SDIST, *targets().values()])
    path = directory / MANIFEST
    require(digest(path) == trusted_digest, "untrusted manifest")
    require(path.read_bytes() == manifest(directory, sha), "artifact or provenance mismatch")
    if staging is not None:
        check_index(json.loads(path.read_bytes()), json.loads(staging.read_bytes()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    build = commands.add_parser("collect")
    build.add_argument("incoming", type=Path)
    build.add_argument("source_digest")
    for action in ("verify", "promote-check"):
        check = commands.add_parser(action)
        check.add_argument("trusted_digest")
        if action == "promote-check":
            check.add_argument("staging", type=Path)
    for command in commands.choices.values():
        command.add_argument("directory", type=Path)
        command.add_argument("sha")
    args = parser.parse_args()
    if args.action == "collect":
        print(collect(args.incoming, args.directory, args.sha, args.source_digest))
    else:
        verify(args.directory, args.sha, args.trusted_digest, getattr(args, "staging", None))
        print(args.action, "OK")


if __name__ == "__main__":
    main()
