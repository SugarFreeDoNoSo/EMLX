"""Enforce CCN <= 9 per Rust and Python function from the repository root."""
from pathlib import Path

import lizard


def functions():
    for directory in ("crates", "python", "reference", "benchmarks", "examples", "tests", "scripts"):
        for path in sorted(Path(directory).rglob("*")):
            if path.suffix in {".rs", ".py"}:
                yield from lizard.analyze_file(str(path)).function_list


def check():
    scores = [(fn.cyclomatic_complexity, fn.location) for fn in functions()]
    print(f"{len(scores)} functions, maximum CCN {max(scores)}")
    violations = [(score, name) for score, name in scores if score >= 10]
    if violations:
        raise SystemExit(str(violations))


if __name__ == "__main__":
    check()
