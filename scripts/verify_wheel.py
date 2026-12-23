"""Verify the native wheel for this interpreter in two fresh external venvs."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import venv

ROOT = Path(__file__).resolve().parents[1]
MATRIX = json.loads((ROOT/"openspec/changes/add-cpu-sgd/matrix.json").read_text())


def verify(wheel, pin):
    with tempfile.TemporaryDirectory() as directory:
        env = Path(directory)/"venv"
        venv.create(env, with_pip=True)
        exe = env/("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        def run(*args):
            subprocess.run([exe, "-I", *args], cwd=directory, check=True)
        run("-m", "pip", "install", "--only-binary=:all:", wheel, "numpy=="+pin)
        run("-m", "pip", "check")
        run("-m", "unittest", "discover", "-s", ROOT/"python/tests", "-v")
        for example in sorted((ROOT/"examples").glob("*.py")):
            run(example)


def main(directory):
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    tag = "cp"+version.replace(".", "")
    wheel, = Path(directory).resolve().glob(f"eml_recurrence-*-{tag}-{tag}-*.whl")
    for pin in MATRIX["numpy_by_cpython"][version]:
        verify(wheel, pin)


if __name__ == "__main__":
    main(sys.argv[1])
