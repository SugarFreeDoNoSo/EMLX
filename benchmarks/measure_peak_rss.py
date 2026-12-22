"""Linux process peak RSS for one backend and one case in a fresh process."""
import argparse
import json
import resource

import compare_torch_cpu as bench


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("emlx", "torch"))
    parser.add_argument("--steps", default=2049, type=int)
    parser.add_argument("--channels", default=32, type=int)
    parser.add_argument("--dtype", default="float32", choices=("float32", "float64"))
    args = parser.parse_args()
    peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    dtype = getattr(bench.np, args.dtype)
    data = bench.make_data(args.steps, args.channels)
    if args.backend == "torch":
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    before = peak()
    if args.backend == "torch":
        outputs = bench.torch_run(data, dtype)
    else:
        outputs = bench.evaluate(bench.scan, data, dtype)
    assert all(bench.np.isfinite(value).all() for value in outputs)
    print(json.dumps(dict(backend=args.backend, dtype=args.dtype, steps=args.steps,
                          channels=args.channels, before_kib=before, peak_kib=peak())))


if __name__ == "__main__":
    main()
