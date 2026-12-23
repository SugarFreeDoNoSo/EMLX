"""Protocol C, CPU only. Import this module before NumPy or Torch."""
import hashlib
import math
import os
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from threadpoolctl import threadpool_info

LENGTHS = (1, 255, 256, 257, 2049, 32000)
SEEDS = (2026, 2027, 2028)
TYPES = ("float32", "float64")
TAU = -1 / math.log(.87)
OMEGA = .43
INITIAL = (.23, -.31)
PHASES = ("forward", "backward", "total")
GROUPS = ("states", "dx", "dinitial", "dtau", "domega")


def setup(backend):
    global torch, api
    if backend != "rust":
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.set_grad_enabled(False)
        assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
    if backend != "eager":
        import emlx_local_lab as api
        assert api.__version__ == "0.1.1.dev3"
        assert api._native.__file__.startswith(sys.prefix + "/")
    pools = threadpool_info()
    assert all(p["num_threads"] == 1 for p in pools)
    return [(p["internal_api"], p["version"], p["num_threads"]) for p in pools]


def inputs(n, dtype, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.standard_normal(n).astype(dtype), rng.standard_normal((n, 2)).astype(dtype)


def digest(x, grad):
    return hashlib.sha256(x.tobytes() + grad.tobytes()).hexdigest()


def coefficients(like):
    q = math.exp(-1 / TAU)
    return like.new_tensor([q * math.cos(OMEGA), q * math.sin(OMEGA)]).unbind()


def forward(x):
    a, b = coefficients(x)
    u, v = x.new_tensor(INITIAL).unbind()
    states = x.new_empty((len(x), 2))
    for i, sample in enumerate(x):
        u, v = a*u - b*v + sample, b*u + a*v
        states[i, 0], states[i, 1] = u, v
    return states


def reverse(states, grad):
    a, b = coefficients(states)
    h0 = states.new_tensor(INITIAL)
    u, v = states.new_zeros(2).unbind()
    da, db = torch.zeros(2, dtype=torch.float64).unbind()
    dx = states.new_empty(len(states))
    for i in reversed(range(len(states))):
        x, y = (states[i-1] if i else h0).double().unbind()
        u, v = u + grad[i, 0], v + grad[i, 1]
        dx[i] = u
        p, q = u.double(), v.double()
        da = da + (p*x + q*y)
        db = db + (q*x - p*y)
        u, v = a*u + b*v, a*v - b*u
    dt = (da*a + db*b) / TAU / TAU
    dw = db*a - da*b
    return dx, torch.stack((u, v)), dt.item(), dw.item()


def rust_forward(x):
    return api.rotate(x, tau=TAU, omega=OMEGA, initial=INITIAL)


def rust_backward(h, g):
    return api.rotate_backward(h, g, tau=TAU, omega=OMEGA, initial=INITIAL)


def rust_total(x, g):
    h = rust_forward(x)
    v = rust_backward(h, g)
    return h, v.dx, v.dinitial, v.dtau, v.domega


def tensor_total(x, g, fwd=forward, rev=reverse):
    h = fwd(torch.from_numpy(x))
    dx, dh, dt, dw = rev(h, torch.from_numpy(g))
    return h.numpy(), dx.numpy(), dh.numpy(), dt, dw


def errors(actual, expected, dtype):
    atol, rtol = (1e-5, 2e-4) if dtype == "float32" else (1e-10, 1e-9)
    report = {}
    for key, value, ref in zip(GROUPS, actual, expected, strict=True):
        np.testing.assert_equal(np.shape(value), np.shape(ref))
        np.testing.assert_equal(np.asarray(value).dtype, np.asarray(ref).dtype)
        delta = np.asarray(value, float) - ref
        err = np.linalg.norm(delta)
        scale = np.linalg.norm(np.asarray(ref, float))
        if not np.isfinite(err) or err > atol + rtol*scale:
            raise ValueError((key, err, scale))
        report[key] = [float(np.max(np.abs(delta))), float(err / scale) if scale else None]
    return report


def parity(x, g):
    return errors(rust_total(x, g), tensor_total(x, g), x.dtype.name)


if __name__ == "__main__":
    print(setup("both"), api._native.__file__, torch.__version__)
    for n in (257, 32000):
        print(n, parity(*inputs(n, "float32", 2026)), flush=True)
