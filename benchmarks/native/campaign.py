"""Run one CPU lane. Each line stores one paired observation or its metadata."""
import json
import os
import random
import sys
import time
from functools import partial
from math import ceil
from time import perf_counter_ns as clock

import rotation as r

BACKENDS = ("rust", "eager")


def emit(**item):
    print(json.dumps(item, allow_nan=False, separators=(",", ":")), flush=True)


def calls(x, g, which, compiled=None):
    if which == "rust":
        h = r.rust_forward(x)
        return (partial(r.rust_forward, x), partial(r.rust_backward, h, g),
                partial(r.rust_total, x, g))
    fwd, rev = (r.forward, r.reverse) if compiled is None else compiled
    tx, tg = r.torch.from_numpy(x), r.torch.from_numpy(g)
    return partial(fwd, tx), partial(rev, fwd(tx), tg), partial(r.tensor_total, x, g, fwd, rev)


def measure(fn, count):
    start = clock()
    fn()
    single = clock() - start
    if count == 1:
        return single, single
    for _ in range(count - 1):
        fn()
    return single, clock() - start


def calibrate(fn):
    count = 1
    for _ in range(6):
        _, elapsed = measure(fn, count)
        if elapsed >= 10_000_000:
            return count
        count = ceil(count * 12_000_000 / elapsed)
    raise RuntimeError("unstable calibration")


def pairs(a, b, seed):
    order = [False, True] * 15
    random.Random(seed).shuffle(order)
    for _ in range(10):
        a()
        b()
    counts = [calibrate(a), calibrate(b)]
    for i, flip in enumerate(order):
        obs = [None, None]
        for k in ((1, 0) if flip else (0, 1)):
            obs[k] = [counts[k], *measure((a, b)[k], counts[k])]
        yield dict(pair=i, order="BA" if flip else "AB", samples=obs)


def cell(n, dtype, seed, compiled=None):
    x, g = r.inputs(n, dtype, seed)
    ref = r.rust_total(x, g)
    other = r.tensor_total(x, g, *(compiled or ()))
    err = r.errors(ref, other, dtype)
    key = dict(n=n, dtype=dtype, seed=seed)
    emit(**key, sha256=r.digest(x, g), errors=err)
    a = calls(x, g, "rust")
    b = calls(x, g, "tensor", compiled)
    for phase, left, right in zip(r.PHASES, a, b, strict=True):
        for pair in pairs(left, right, seed):
            emit(**key, phase=phase, **pair)


def lane(dtype, seed, lengths):
    start = time.time()
    pools = r.setup("both")
    emit(start=start, pools=pools, cpu=sorted(os.sched_getaffinity(0)),
         torch=r.torch.__version__, numpy=r.np.__version__, wheel=r.api.__version__)
    for n in lengths:
        cell(n, dtype, seed)
    emit(seconds=time.time() - start, cpu_seconds=time.process_time())


if __name__ == "__main__":
    lane(sys.argv[1], int(sys.argv[2]), list(map(int, sys.argv[3:])) or reversed(r.LENGTHS))
