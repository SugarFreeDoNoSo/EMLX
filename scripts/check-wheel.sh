#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
wheel=$(realpath "$1")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
python -m venv env
env/bin/python -I -m pip install "$wheel" "${2:-numpy>=1.26}"
env/bin/python -I -m pip check
env/bin/python -I -m unittest discover -s "$root/python/tests" -v
env/bin/python -I "$root/examples/rotation.py"
env/bin/python -I "$root/examples/chunks.py"
env/bin/python -I "$root/examples/backward.py"
env/bin/python -I "$root/examples/batch.py"
env/bin/python -I "$root/examples/sgd.py"
python -m mypy --strict --python-executable env/bin/python "$root/python/tests/typing_contract.py" "$root/examples/backward.py" "$root/examples/chunks.py"
