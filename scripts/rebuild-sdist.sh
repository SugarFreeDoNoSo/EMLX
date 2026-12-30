#!/usr/bin/env bash
# Linux check. Use the same absolute source path for CycloneDX path references.
set -euo pipefail
archive=$(realpath "$1")
work=$(mktemp -d)
export SOURCE_DATE_EPOCH=1798040704
for pass in first second; do
    mkdir "$work/src"
    tar -xzf "$archive" -C "$work/src" --strip-components=1
    (cd "$work/src" && maturin build --release --locked -o "$work/$pass")
    mv "$work/src" "$work/$pass-source"
done
sha256sum "$work"/{first,second}/*.whl
cmp "$work"/first/*.whl "$work"/second/*.whl
