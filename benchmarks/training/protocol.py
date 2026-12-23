"""T correctness campaign. Run from a clean wheel environment, one seed per process."""
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path
from time import perf_counter_ns

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import torch
import eml_recurrence as api
from eml_recurrence import batch, training

START = (4., .43)
SHAPES = [(1, 1, 2049), (1, 1, 257), (4, 32, 257), (1, 128, 257)]


def trace(x, t, w, initial):
    r = torch.exp(-1/t)
    a, b = (r*w.cos()).to(x.dtype), (r*w.sin()).to(x.dtype)
    u, v = initial.unbind(-1)
    states = []
    for sample in x.unbind(-1):
        u, v = a*u-b*v+sample, b*u+a*v
        states.append(torch.stack((u, v), -1))
    return torch.stack(states, -2), a, b


def vjp(h, diff, a, b, t):
    u = v = torch.zeros_like(h[..., 0, 0])
    da = db = u.double()
    dx = torch.empty_like(diff[..., 0])
    g = diff / dx.numel()
    zero = torch.zeros_like(h[..., 0, :])
    for i in reversed(range(dx.shape[-1])):
        x, y = (h[..., i-1, :] if i else zero).double().unbind(-1)
        gu, gv = g[..., i, :].unbind(-1)
        u, v = u+gu, v+gv
        dx[..., i] = u
        p, q = u.double(), v.double()
        da, db = da+(p*x+q*y), db+(q*x-p*y)
        u, v = a*u+b*v, a*v-b*u
    dt, dw = (da*a+db*b)/t/t, db*a-da*b
    return dx, torch.stack((u, v), -1), sum(dt.flatten().tolist()), sum(dw.flatten().tolist())


class Reference:
    def __init__(self, data):
        self.x, self.y = map(torch.from_numpy, data)
        self.initial = self.x.new_zeros((*self.x.shape[:2], 2))
        self.p = torch.tensor(START, dtype=torch.float64)
        self.opt = torch.optim.SGD([self.p], lr=.01, foreach=False, fused=False)

    def step(self, params):
        self.p.copy_(self.p.new_tensor(params))
        t, w = self.p.unbind()
        h, a, b = trace(self.x, t, w, self.initial)
        diff = h-self.y
        loss = diff.double().square().sum().item()/(2*self.x.numel())
        _, _, dt, dw = vjp(h, diff, a, b, t)
        self.p.grad = self.p.new_tensor([dt, dw])
        self.opt.step()
        return loss, dt, dw, *self.p.tolist()

    def loss(self, params):
        h, _, _ = trace(self.x, *self.p.new_tensor(params), self.initial)
        return (h-self.y).double().square().sum().item()/(2*self.x.numel())


def fixture(shape, dtype, rng):
    x = rng.standard_normal(shape).astype(dtype)
    y = batch.rotate(x, tau=6., omega=.2)
    tx = torch.from_numpy(x)
    teacher = torch.tensor([6., .2], dtype=torch.float64)
    h = trace(tx, *teacher, tx.new_zeros((*shape[:2], 2)))[0]
    np.testing.assert_array_equal(h.numpy(), y)
    return x, y


def gate(data):
    x, y = data
    tx = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    z = tx.new_zeros((*x.shape[:2], 2), requires_grad=True)
    t, w = [tx.new_tensor(value, requires_grad=True) for value in START]
    h = trace(tx, t, w, z)[0]
    objective = (h-torch.from_numpy(y)).square().sum()/(2*x.size)
    ref = (h, *torch.autograd.grad(objective, (tx, z, t, w)))
    states = batch.rotate(x, tau=4., omega=.43)
    g = batch.rotate_backward(states, (states-y)/float(x.size), tau=4., omega=.43)
    values = states, g.dx, g.dinitial, g.dtau, g.domega
    return {k: compare(v, r.detach().numpy(), x.dtype) for k, v, r in
            zip(("H", "dx", "dh0", "dtau", "domega"), values, ref, strict=True)}


def compare(value, ref, dtype):
    atol, rtol = (1e-10, 1e-9) if dtype == np.float64 else (1e-5, 2e-4)
    delta = np.asarray(value, dtype=float)-ref
    error, scale = np.linalg.norm(delta), np.linalg.norm(ref)
    if not math.isfinite(error) or error > atol+rtol*scale:
        raise ValueError((error, scale))
    return float(np.max(abs(delta))), float(error/scale) if scale else None


def check(left, right, dtype):
    eps = 1e-8 if dtype == np.float64 else 1e-3
    values = np.array([left, right])
    delta = abs(values[0]-values[1])
    if not np.isfinite(values).all() or np.any(delta > eps*(1+abs(values[1]))):
        raise ValueError((left, right))
    return delta


def timings(functions, seed):
    order = [0, 1]*15
    random.Random(seed).shuffle(order)
    for _ in range(10):
        for f in functions:
            f(START)
    for first in order:
        times = [0, 0]
        for i in (first, 1-first):
            start = perf_counter_ns()
            functions[i](START)
            times[i] = perf_counter_ns()-start
        yield [first, *times]


def train(data, valid, seed):
    dtype = data[0].dtype
    ref, val = Reference(data), Reference(valid)
    def step(params):
        return training.sgd_step(*data, tau=params[0], omega=params[1])
    a = b = START
    maxima = np.zeros(6)
    snapshots = {}
    improved = []
    for i in range(101):
        u, v = step(a), ref.step(b)
        left = (*u, training.loss(*valid, tau=a[0], omega=a[1]))
        right = (*v, val.loss(b))
        maxima = np.maximum(maxima, check(left, right, dtype))
        if i in (0, 1, 10, 100):
            snapshots[i] = [(*a, *left[:3], left[-1]), (*b, *right[:3], right[-1])]
        if i < 100:
            a, b = u[-2:], v[-2:]
    for start, end in zip(snapshots[0], snapshots[100]):
        improved.append(end[-1] < start[-1])
    return dict(checkpoints=snapshots, max_abs=maxima.tolist(), improved=improved,
                ns=list(timings((step, ref.step), seed)))


def run(dtype, seed):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert Path(api._native.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    for shape in SHAPES:
        rng = np.random.Generator(np.random.PCG64(seed))
        data, valid = fixture(shape, dtype, rng), fixture(shape, dtype, rng)
        digest = hashlib.sha256(b''.join(v.tobytes() for v in (*data, *valid))).hexdigest()
        g = gate(data)
        result = train(data, valid, seed)
        print(json.dumps(dict(seed=seed, dtype=dtype, shape=shape, sha256=digest, G=g,
                              torch=torch.__version__, numpy=np.__version__, wheel=api.__version__,
                              **result), allow_nan=False, separators=(',', ':')), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
