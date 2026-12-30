"""Measure the optional shared-library control separately from eager."""
import os
import tempfile
import time
from pathlib import Path

import campaign as c
import rotation as r


def build(directory):
    from torch.utils.cpp_extension import load
    os.environ["MAX_JOBS"] = "1"
    start = time.perf_counter_ns()
    load(name="emlx_cpu_control", sources=[str(Path(__file__).with_name("control.cpp"))],
         build_directory=directory, extra_cflags=["-O3", "-ffp-contract=off"],
         is_python_module=False, with_cuda=False)
    elapsed = time.perf_counter_ns() - start
    ops = r.torch.ops.emlx_control
    return elapsed, (lambda x: ops.forward(x, r.TAU, r.OMEGA),
                     lambda h, g: ops.reverse(h, g, r.TAU, r.OMEGA))


def run():
    pools = r.setup("both")
    start = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        build_ns, kernels = build(tmp)
        c.emit(start=start, pools=pools, cpu=sorted(os.sched_getaffinity(0)), build_ns=build_ns)
        for dtype in r.TYPES:
            for seed in r.SEEDS:
                for n in r.LENGTHS:
                    c.cell(n, dtype, seed, kernels)
    c.emit(seconds=time.time()-start)


if __name__ == "__main__":
    run()
