"""Compare the shipped NumPy scan with a PyTorch eager CPU/autograd baseline."""
import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
import numpy as np  # noqa: E402
from emlx_scan import evaluate, make_data, scan  # noqa: E402


def torch_run(inputs, dtype):
    import torch
    x, dy, a, b, c, d = [
        torch.from_numpy(v.astype(dtype, copy=False)).requires_grad_(i != 1)
        for i, v in enumerate(inputs)
    ]
    prev = older = torch.zeros_like(a, requires_grad=False)
    states = []
    for row in x.unbind():
        current = row + a * prev + b * older
        states.append(current)
        older, prev = prev, current
    q = torch.stack(states)
    lag = torch.cat((torch.zeros_like(q[:1]), q[:-1]))
    y = q * c + lag * d
    dx, *params = torch.autograd.grad((y * dy).sum(), (x, a, b, c, d))
    return y.detach().numpy(), dx.numpy(), torch.stack(params).numpy()


def run_repetitions(functions, repeats):
    samples = {name: [] for name in functions}
    results = {name: fn() for name, fn in functions.items()}
    names = list(functions)
    for rep in range(repeats):
        for name in names if rep % 2 == 0 else names[::-1]:
            start = time.perf_counter()
            functions[name]()
            samples[name].append((time.perf_counter() - start) * 1000)
    return results, {
        name: {"median_ms": statistics.median(values), "samples_ms": values}
        for name, values in samples.items()
    }


def compare(steps, channels, dtype, repeats):
    inputs = make_data(steps, channels)
    outputs, timings = run_repetitions({
        "emlx_numpy_scan_manual_grad": lambda: evaluate(scan, inputs, dtype),
        "pytorch_eager_serial_autograd": lambda: torch_run(inputs, dtype),
    }, repeats)
    numpy_values, torch_values = outputs.values()
    errors = {}
    for name, actual, baseline in zip(("output", "input_grad", "parameter_grads"),
                                      numpy_values, torch_values):
        actual, baseline = actual.astype(np.float64), baseline.astype(np.float64)
        norm = np.linalg.norm(baseline)
        errors[name] = dict(relative_l2=float(np.linalg.norm(actual - baseline) / norm),
                            max_abs=float(np.max(np.abs(actual - baseline))))
    limit = 1e-10 if dtype == np.float64 else 2e-4
    return dict(
        steps=steps, channels=channels, dtype=np.dtype(dtype).name, seed=2026,
        relative_l2_limit=limit, parity=all(e["relative_l2"] <= limit for e in errors.values()),
        errors=errors, timings=timings,
    )


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", nargs="+", type=int, default=[257, 2049])
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cases = [compare(n, args.channels, dtype, args.repeats)
             for n in args.steps for dtype in (np.float64, np.float32)]
    print(json.dumps({
        "host": platform.platform(), "python": platform.python_version(),
        "numpy": np.__version__, "torch": torch.__version__,
        "threads": torch.get_num_threads(), "cases": cases,
    }, indent=2))
    return 0 if all(case["parity"] for case in cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
