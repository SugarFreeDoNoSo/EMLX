"""Same block scan and analytical gradient in EMLX NumPy and PyTorch CPU."""
import argparse
import json
import platform
import random
import statistics
import time

from compare_torch_cpu import evaluate, make_data, np, scan
import torch


def torch_scan(x, a, b, length=256):
    t, channels = x.shape
    blocks = (t + length - 1) // length
    seq = torch.nn.functional.pad(x, (0, 0, 0, blocks * length - t))
    seq = seq.reshape(blocks, length, channels)
    local = x.new_zeros((blocks, length + 2, channels))
    powers = x.new_zeros((length + 2, channels))
    powers[1] = 1
    for j in range(length):
        local[:, j + 2] = seq[:, j] + a * local[:, j + 1] + b * local[:, j]
        powers[j + 2] = a * powers[j + 1] + b * powers[j]
    u, v = local[:, -1].clone(), local[:, -2].clone()
    aa, ab, ba, bb = powers[-1], b * powers[-2], powers[-2], b * powers[-3]
    distance = 1
    while distance < blocks:
        left, right = slice(None, -distance), slice(distance, None)
        nu = u[right] + aa * u[left] + ab * v[left]
        nv = v[right] + ba * u[left] + bb * v[left]
        u[right], v[right] = nu, nv
        distance *= 2
        if distance < blocks:
            aa, ab, ba, bb = (
                aa * aa + ab * ba, ab * (aa + bb), ba * (aa + bb), ba * ab + bb * bb
            )
    out = local[:, 2:]
    out[1:] += (u[:-1, None, :] * powers[None, 2:]
                + v[:-1, None, :] * (b * powers[1:-1])[None, :, :])
    return out.reshape(-1, channels)[:t]


@torch.inference_mode()
def torch_manual(inputs):
    x, dy, a, b, c, d = inputs
    q = torch_scan(x, a, b)
    y = q * c
    y[1:] += q[:-1] * d
    rhs = dy * c
    rhs[:-1] += d * dy[1:]
    dx = torch_scan(rhs.flip(0), a, b).flip(0)
    params = torch.stack([
        (dx[1:] * q[:-1]).sum(dim=0, dtype=torch.float64),
        (dx[2:] * q[:-2]).sum(dim=0, dtype=torch.float64),
        (dy * q).sum(dim=0, dtype=torch.float64),
        (dy[1:] * q[:-1]).sum(dim=0, dtype=torch.float64),
    ])
    return y, dx, params


def elapsed(fn):
    t0 = time.perf_counter_ns()
    fn()
    return (time.perf_counter_ns() - t0) / 1e6


def parity(ref, got, dtype):
    errors = {}
    for label, x, y in zip(("output", "input_gradient", "parameter_gradients"), ref, got):
        x, y = x.astype(np.float64), y.astype(np.float64)
        diff = x - y
        errors[label] = {
            "relative_l2": float(np.linalg.norm(diff) / np.linalg.norm(x)),
            "max_abs": float(np.max(np.abs(diff))),
        }
    limit = 2e-6 if dtype == np.float32 else 1e-11
    passed = all(e["relative_l2"] <= limit for e in errors.values())
    return errors, limit, passed


def sample_pairs(np_fn, pt_fn, repetitions):
    for _ in range(2):
        np_fn()
        pt_fn()
    pairs = []
    orders = [False, True] * (repetitions // 2) + ([False] if repetitions % 2 else [])
    random.Random(2026).shuffle(orders)
    for torch_first in orders:
        if torch_first:
            pt, n = elapsed(pt_fn), elapsed(np_fn)
        else:
            n, pt = elapsed(np_fn), elapsed(pt_fn)
        pairs.append({"numpy_ms": n, "torch_ms": pt, "torch_first": torch_first})
    return pairs


def paired_case(length, channels, dtype, repetitions):
    inputs = tuple(v.astype(dtype, copy=False) for v in make_data(length, channels))
    torch_inputs = tuple(torch.from_numpy(v) for v in inputs)
    np_fn = lambda: evaluate(scan, inputs, dtype)
    pt_fn = lambda: torch_manual(torch_inputs)
    ref = np_fn()
    got = tuple(v.numpy() for v in pt_fn())
    errors, limit, passed = parity(ref, got, dtype)
    pairs = sample_pairs(np_fn, pt_fn, repetitions)
    return {
        "steps": length, "channels": channels, "dtype": np.dtype(dtype).name,
        "block_steps": 256, "passed": passed, "relative_l2_limit": limit, "errors": errors,
        "numpy_ms_median": statistics.median(p["numpy_ms"] for p in pairs),
        "torch_ms_median": statistics.median(p["torch_ms"] for p in pairs),
        "torch_over_numpy_paired_median": statistics.median(
            p["torch_ms"] / p["numpy_ms"] for p in pairs),
        "samples": pairs,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--label", default="baseline")
    args = p.parse_args()
    if args.repeats < 2:
        p.error("--repeats must be at least 2")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cases = [paired_case(steps, channels, dtype, args.repeats)
             for steps, channels in ((2049, 32), (32000, 128))
             for dtype in (np.float32, np.float64)]
    print(json.dumps(dict(label=args.label, host=platform.platform(), python=platform.python_version(),
                          threads=torch.get_num_threads(), numpy=np.__version__,
                          torch=torch.__version__, cases=cases), indent=2))
    return 0 if all(c["passed"] for c in cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
