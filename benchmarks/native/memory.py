"""Fresh Linux children, one backend per parent. Import profilers only after RSS."""
import os
import resource
import sys
import tempfile
import time
from pathlib import Path

from campaign import emit
import rotation as r


def rss():
    lines = Path("/proc/self/status").read_text().splitlines()
    return int(next(row.split()[1] for row in lines if row.startswith("VmRSS:")))


def profile(fn):
    import memray
    from memray._memray import compute_statistics
    with tempfile.TemporaryDirectory() as tmp:
        target = str(Path(tmp) / "trace.bin")
        with memray.Tracker(target):
            result = fn()
        stats = compute_statistics(target)
        assert result is not None
        return dict(allocs=stats.total_num_allocations,
                    requested=stats.total_memory_allocated, live_peak=stats.peak_memory_allocated)


def prepare(which, phase, x, g):
    if which == "rust":
        if phase == "forward":
            return lambda: r.rust_forward(x)
        if phase == "total":
            return lambda: r.rust_total(x, g)
        h = r.rust_forward(x)
        return lambda: r.rust_backward(h, g)
    if phase == "total":
        return lambda: r.tensor_total(x, g)
    tx, tg = r.torch.from_numpy(x), r.torch.from_numpy(g)
    if phase == "forward":
        return lambda: r.forward(tx)
    h = r.forward(tx)
    return lambda: r.reverse(h, tg)


def buffers(n, width, phase):
    # Logical payload including initial state, implicit terminal and scalar outputs.
    sizes = {"forward": (n+2, 2*n, 0), "backward": (4*n+4, n+2, 16),
             "total": (3*n+4, 3*n+2, 16)}
    inputs, outputs, extra = sizes[phase]
    return dict(input_bytes=inputs*width, output_bytes=outputs*width+extra)


def sample(which, phase, n, dtype, seed, repeat):
    base = rss()
    x, g = r.inputs(n, dtype, seed)
    fn = prepare(which, phase, x, g)
    ready = rss()
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    start = time.perf_counter_ns()
    result = fn()
    cold_ns = time.perf_counter_ns() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert result is not None
    del result
    metrics = profile(fn) if repeat == 0 else {}
    emit(backend=which, phase=phase, n=n, dtype=dtype, seed=seed, repeat=repeat,
         base_kib=base, ready_kib=ready, before_peak_kib=before, peak_kib=peak,
         first_ns=cold_ns, **buffers(n, x.itemsize, phase), **metrics)


def child(*args):
    pid = os.fork()
    if not pid:
        sample(*args)
        os._exit(0)
    if os.waitpid(pid, 0)[1]:
        raise RuntimeError(args)


def collect(backend, seed, lengths):
    r.setup(backend)
    for n in lengths:
        for dtype in r.TYPES:
            for phase in r.PHASES:
                for rep in range(3):
                    child(backend, phase, n, dtype, seed, rep)


if __name__ == "__main__":
    collect(sys.argv[1], int(sys.argv[2]), list(map(int, sys.argv[3:])) or r.LENGTHS)
