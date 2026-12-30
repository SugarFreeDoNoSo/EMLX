"""Protocol G, executed against the installed extension."""
import cmath
import math
import unittest

import numpy as np
from eml_recurrence import rotate, rotate_backward

TAU = -1 / math.log(0.87)
PARAMS = dict(tau=TAU, omega=0.43)
LENGTHS = (0, 1, 5, 255, 256, 257, 513, 2049)
DTYPES = (np.float32, np.float64)
NAMES = ("states", "dx", "dinitial", "dtau", "domega")


def data(n, dtype, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    return (rng.standard_normal(n).astype(dtype),
            rng.standard_normal((n, 2)).astype(dtype),
            np.array([0.23, -0.31], dtype), np.array([0.41, -0.37], dtype))


def cases():
    for dtype in DTYPES:
        for n in LENGTHS:
            for seed in (2026, 2027, 2028):
                yield data(n, dtype, seed)


def native(x, grad, initial, terminal):
    h = rotate(x, initial=initial, **PARAMS)
    g = rotate_backward(h, grad, initial=initial, terminal=terminal, **PARAMS)
    return h, g.dx, g.dinitial, g.dtau, g.domega


def complex_oracle(x, grad, initial, terminal):
    """FP64 complex adjoint with direct tau and angle sensitivities."""
    c = cmath.exp(-1 / TAU + 0.43j)
    z = [complex(*initial)]
    for sample in x:
        z.append(c * z[-1] + float(sample))
    v = complex(*terminal)
    dx = np.empty(len(x))
    dtau = domega = 0.0
    for i in reversed(range(len(x))):
        v += complex(*grad[i])
        dx[i] = v.real
        dot = v.conjugate() * c * z[i]
        dtau += dot.real / TAU**2
        domega -= dot.imag
        v *= c.conjugate()
    h = np.array([[w.real, w.imag] for w in z[1:]]).reshape(-1, 2)
    return h, dx, np.array([v.real, v.imag]), dtau, domega


def compare(actual, expected, dtype, report):
    atol, rtol = (1e-5, 2e-4) if dtype == np.float32 else (1e-10, 1e-9)
    for key, a, b in zip(NAMES, actual, expected, strict=True):
        ref = np.asarray(b, dtype=float)
        np.testing.assert_equal(np.shape(a), ref.shape)
        delta = np.asarray(a, dtype=float) - ref
        err, scale = np.linalg.norm(delta), np.linalg.norm(ref)
        if not np.isfinite(err) or err > atol + rtol * scale:
            raise AssertionError((key, dtype, ref.shape, err, scale))
        metrics = (np.max(np.abs(delta), initial=0.), err / scale if scale else 0.)
        report[key] = np.maximum(report.get(key, (0., 0.)), metrics)


def chunks(x, grad, initial, terminal, cuts):
    offsets = [0, *cuts, len(x)]
    state = initial
    blocks = []
    for start, end in zip(offsets, offsets[1:]):
        h = rotate(x[start:end], initial=state, **PARAMS)
        blocks.append((h, grad[start:end], state))
        if len(h):
            state = h[-1]
    dx = []
    dtau = domega = 0.
    for h, local, state in reversed(blocks):
        g = rotate_backward(h, local, initial=state, terminal=terminal, **PARAMS)
        dx.append(g.dx)
        terminal = g.dinitial
        dtau += g.dtau
        domega += g.domega
    return np.concatenate([b[0] for b in blocks]), np.concatenate(dx[::-1]), terminal, dtau, domega


def objective(p, grad, terminal):
    x, initial, tau, omega = p[:-4], p[-4:-2], p[-2], p[-1]
    h = rotate(x, initial=initial, tau=tau, omega=omega)
    final = h[-1] if len(h) else initial
    return np.sum(h * grad) + final @ terminal


def check_differences(x, grad, initial, terminal):
    p = np.r_[x, initial, TAU, 0.43]
    _, dx, dh, dt, dw = native(x, grad, initial, terminal)
    v = np.r_[dx, dh, dt, dw]
    n = len(x)
    indices = set(range(n + 4)) if n <= 5 else {0, 1, 2, 254, n-1, *range(n, n+4)}
    for cut in range(256, n, 256):
        indices.update((cut - 1, cut, min(cut + 1, n - 1)))
    worst = 0.
    for i in indices:
        step = np.zeros_like(p)
        step[i] = 1e-6 * max(1., abs(p[i]))
        fd = (objective(p + step, grad, terminal) - objective(p - step, grad, terminal)) / (2 * step[i])
        np.testing.assert_allclose(v[i], fd, atol=1e-7, rtol=1e-5)
        worst = max(worst, abs(fd - v[i]))
    return worst


class BackwardTests(unittest.TestCase):
    def test_complex_and_chunks(self):
        report = {dtype: {} for dtype in DTYPES}
        for args in cases():
            x = args[0]
            full = native(*args)
            compare(full, complex_oracle(*args), x.dtype, report[x.dtype.type])
            cuts = [i for i in (0, 1, 2, 2, 255, 256, 257) if i <= len(x)]
            for split in (cuts, list(range(256, len(x), 256))):
                pieces = chunks(*args, split)
                np.testing.assert_array_equal(full[0], pieces[0])
                compare(pieces, full, x.dtype, {})
        print("complex reference max abs and relative L2", report)

    def test_central(self):
        print("central max abs", max(check_differences(*a) for a in cases() if a[0].dtype == np.float64))

    def test_impulses(self):
        for dtype in DTYPES:
            for index in (None, 255, 256):
                x, grad, h, seed = data(513, dtype, 2026)
                x.fill(0)
                if index is not None:
                    x[index] = 1
                compare(chunks(x, grad, h, seed, [256, 256, 512]),
                        complex_oracle(x, grad, h, seed), dtype, {})

    def test_scalar_detach(self):
        x = np.array([.3, .6, -.2, .1, 1.1])
        initial = np.array([.23, -.31])
        h = rotate(x, initial=initial, **PARAMS)
        grad = h - [[.1, .2], [-1., .4], [.2, .8], [.2, -.1], [.9, .4]]
        self.assertAlmostEqual(float(np.sum(grad**2) / 2), 3.034943934320234, delta=1e-12)
        tail = rotate_backward(h[2:], grad[2:], initial=h[1], **PARAMS)
        np.testing.assert_allclose(tail.dinitial, [1.002256262395655, -.372762610986249], atol=1e-12, rtol=0)
        full = native(x, grad, initial, (0., 0.))
        joined = chunks(x, grad, initial, (0., 0.), [2, 2])
        for a, b in zip(full, joined):
            np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
        detached = rotate_backward(h[:2], grad[:2], initial=initial, **PARAMS)
        gap = full[1][1] - detached.dx[1]
        self.assertGreater(gap, 1.)
        self.assertAlmostEqual(gap, tail.dinitial[0], delta=1e-12)

    def test_empty(self):
        for dtype in DTYPES:
            x, grad, h, seed = data(0, dtype, 2026)
            for end in (seed, np.zeros(2, dtype)):
                _, dx, dh, dt, dw = native(x, grad, h, end)
                self.assertEqual((dx.shape, dx.dtype, dh.dtype), ((0,), dtype, dtype))
                np.testing.assert_array_equal(dh, end)
                self.assertEqual((dt, dw), (0., 0.))

    def test_terminal_once(self):
        for dtype in DTYPES:
            h = np.array([[1., 0.]], dtype)
            h.flags.writeable = False
            g = rotate_backward(h, h, terminal=(2., 3.), **PARAMS)
            np.testing.assert_array_equal(g.dx, [3.])
            self.assertEqual((g.dx.dtype, g.dinitial.dtype), (dtype, dtype))
            self.assertEqual((g.dtau, g.domega), (0., 0.))

    def test_layout(self):
        h = np.ones((3, 2))
        bad = np.ndarray((3, 2), dtype=float, buffer=bytearray(49), offset=1)
        for other in (bad, h[::-1], h.T, h[:2], h[:, 0], np.asfortranarray(h)):
            with self.assertRaises(ValueError):
                rotate_backward(h, other, **PARAMS)
        for other in (h.astype("f4"), h.astype(int), np.ma.array(h), h.tolist(), h.byteswap().view(h.dtype.newbyteorder())):
            with self.assertRaises(TypeError):
                rotate_backward(other, h, **PARAMS)

    def test_domain(self):
        h = np.empty((0, 2))
        for kw in (dict(tau=-1), dict(tau=0), dict(omega=np.inf), dict(tau=np.nan),
                   dict(terminal=[0]), dict(initial=np.ones((2, 1)))):
            with self.assertRaises(ValueError):
                rotate_backward(h, h, **(PARAMS | kw))
        for kw in (dict(omega=True), dict(terminal=(1j, 0)), dict(initial=None)):
            with self.assertRaises(TypeError):
                rotate_backward(h, h, **(PARAMS | kw))
