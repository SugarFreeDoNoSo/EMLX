"""Record host and fresh interpreter import costs separately from warm measurements."""
import hashlib
import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path


def cold(module):
    start = time.perf_counter_ns()
    subprocess.run([sys.executable, "-I", "-c", "import " + module], check=True)
    return time.perf_counter_ns() - start


def value(file, key):
    line = next(line for line in Path(file).read_text().splitlines() if line.startswith(key))
    return line.split(":", 1)[1].strip()


def manifest():
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    versions = {name: md.version(name) for name in
                ("emlx-local-lab", "numpy", "torch", "threadpoolctl", "memray", "ninja", "lizard")}
    return dict(versions=versions, python=platform.python_version(), os=platform.platform(),
                cpu=value("/proc/cpuinfo", "model name"), ram=value("/proc/meminfo", "MemTotal"),
                logical=os.cpu_count(), clock=time.get_clock_info("perf_counter").implementation,
                compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
                lock_sha256=hashlib.sha256(Path("../../Cargo.lock").read_bytes()).hexdigest(),
                source="109d66cf735e4b0d2a6dfbf24ff9cfc0605e2512",
                cold_ns={lib: [cold(lib) for _ in range(3)] for lib in ("emlx_local_lab", "torch")},
                hourly_rate=None, billed_seconds=None)


if __name__ == "__main__":
    print(json.dumps(manifest(), indent=2))
