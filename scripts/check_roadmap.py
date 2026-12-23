"""Check local Markdown targets and roadmap identifiers from the repository root."""
from collections import Counter
from pathlib import Path
import re
import subprocess


def check_links():
    paths = subprocess.check_output(["git", "ls-files", "*.md"], text=True).splitlines()
    for path in map(Path, paths):
        for link in re.findall(r"\]\(([^)#\s]+)", path.read_text(encoding="utf8")):
            if not link.startswith(("https://", "http://", "mailto:")):
                assert (path.parent/link).exists(), (path, link)


def main():
    rows = re.findall(r"^\| (M\d+) \| [^|]+ \| ([^|]+) \|", Path("ROADMAP.md").read_text(), re.M)
    ids = {f"M{i}" for i in range(12)}
    assert len(rows) == len(ids) and {key for key, _ in rows} == ids
    dependencies = Path("openspec/roadmap.md").read_text()
    assert set(re.findall(r"\bM\d+\b", dependencies)) == ids
    for entry in ("README.md", "README.es.md", "docs/python.md", "docs/architecture.md",
                  "docs/release.md", "openspec/roadmap.md", "benchmarks/MATRIX.md"):
        assert "ROADMAP.md)" in Path(entry).read_text(), entry
    check_links()
    print(Counter(state.split()[0] for _, state in rows))


if __name__ == "__main__":
    main()
