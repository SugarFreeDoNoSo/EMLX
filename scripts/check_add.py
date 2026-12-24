"""Independent CPU oracles for the installed wheel. Run with python -I."""
import numpy as np
import torch

from eml_recurrence import add


def check(x, y):
    actual = add(x, y)
    a, b = torch.from_numpy(x), torch.from_numpy(y)
    for reference in (np.asarray(np.add(x, y)), torch.add(a, b).numpy(), a.add(b).numpy()):
        np.testing.assert_array_equal(actual, reference, strict=True)
        np.testing.assert_array_equal(np.signbit(actual[actual == 0]),
                                      np.signbit(reference[reference == 0]))


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(2026)
    count = 0
    for dtype in (np.float32, np.float64):
        for shape in ((), (0,), (3, 0, 1), (1,), (257,), (2, 3, 4096)):
            check(rng.standard_normal(shape).astype(dtype), rng.standard_normal(shape).astype(dtype))
            count += 1
        check(np.array([-0., np.nan, np.inf, -np.inf], dtype), np.array([-0., 1., 2., 3.], dtype))
        count += 1
    print(np.__version__, torch.__version__, count, "cases per oracle passed")


if __name__ == "__main__":
    main()
