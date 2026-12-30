"""M11 through the installed package."""
import itertools
import unittest

import numpy as np
from eml_recurrence import batch, rotate, rotate_backward

PARAMS = dict(tau=5.3, omega=.43)
TYPES = (np.float32, np.float64)


def sample(dtype, b, c, n):
    rng = np.random.default_rng(2026)
    return tuple(rng.normal(size=(b, c, *shape)).astype(dtype)
                 for shape in ((n,), (n, 2), (2,), (2,)))


class BatchTests(unittest.TestCase):
    def test_grid(self):
        for dtype, b, c in itertools.product(TYPES, (1, 4), (1, 32, 128)):
            with self.subTest(dtype=dtype, batch=b, channels=c):
                self.compare(*sample(dtype, b, c, 257))

    def compare(self, x, g, start, end):
        x.flags.writeable = False
        h = batch.rotate(x, initial=start, **PARAMS)
        v = batch.rotate_backward(h, g, initial=start, terminal=end, **PARAMS)
        self.assertEqual(h.shape, (*x.shape, 2))
        for output in (h, v.dx, v.dinitial):
            self.assertTrue(output.flags.c_contiguous and output.flags.writeable)
            self.assertFalse(np.shares_memory(output, x))
            self.assertEqual(output.dtype, x.dtype)
        dt = dw = 0.
        for idx in np.ndindex(x.shape[:2]):
            ref = rotate(x[idx], initial=start[idx], **PARAMS)
            adj = rotate_backward(ref, g[idx], initial=start[idx], terminal=end[idx], **PARAMS)
            np.testing.assert_array_equal(h[idx], ref)
            np.testing.assert_array_equal(v.dx[idx], adj.dx)
            np.testing.assert_array_equal(v.dinitial[idx], adj.dinitial)
            dt += adj.dtau
            dw += adj.domega
        self.assertEqual((v.dtau, v.domega), (dt, dw))

    def test_chunks(self):
        for dtype in TYPES:
            x, g, start, end = sample(dtype, 2, 3, 257)
            h = batch.rotate(x, initial=start, **PARAMS)
            v = batch.rotate_backward(h, g, initial=start, terminal=end, **PARAMS)
            left = batch.rotate(x[:, :, :256].copy(), initial=start, **PARAMS)
            split = left[:, :, -1].copy()
            right = batch.rotate(x[:, :, 256:].copy(), initial=split, **PARAMS)
            np.testing.assert_array_equal(np.concatenate((left, right), 2), h)
            tail = batch.rotate_backward(right, g[:, :, 256:].copy(), initial=split,
                                         terminal=end, **PARAMS)
            empty = batch.rotate(x[:, :, :0], initial=split, **PARAMS)
            mid = batch.rotate_backward(empty, empty, initial=split, terminal=tail.dinitial, **PARAMS)
            self.assertEqual(mid.dx.shape, (2, 3, 0))
            self.assertEqual((mid.dtau, mid.domega), (0., 0.))
            np.testing.assert_array_equal(mid.dinitial, tail.dinitial)
            head = batch.rotate_backward(left, g[:, :, :256].copy(), initial=start,
                                         terminal=mid.dinitial, **PARAMS)
            np.testing.assert_array_equal(head.dinitial, v.dinitial)
            np.testing.assert_array_equal(np.concatenate((head.dx, tail.dx), 2), v.dx)
            np.testing.assert_allclose([head.dtau+tail.dtau, head.domega+tail.domega],
                                       [v.dtau, v.domega], atol=1e-10, rtol=1e-9)

    def test_invalid(self):
        for dtype in TYPES:
            x, g, start, end = sample(dtype, 2, 3, 5)
            for bad in (x[:, :, ::2], x[0], x[:0], x[:, :0], np.asfortranarray(x)):
                with self.assertRaises(ValueError):
                    batch.rotate(bad, **PARAMS)
            with self.assertRaises(TypeError):
                batch.rotate(np.ma.array(x), **PARAMS)
            with self.assertRaises(TypeError):
                batch.rotate_backward(g, g.astype(np.int32), **PARAMS)
            with self.assertRaises(ValueError):
                batch.rotate_backward(g, g, terminal=end[0], **PARAMS)
            with self.assertRaises(ValueError):
                batch.rotate_backward(g, g[::-1], **PARAMS)
            with self.assertRaises(ValueError):
                batch.rotate(x, tau=0, omega=.43, initial=start)

    def test_shared_gradients(self):
        x, g, _, _ = sample(np.float64, 2, 3, 7)
        h = batch.rotate(x, **PARAMS)
        v = batch.rotate_backward(h, g, **PARAMS)
        for key, expected in (("tau", v.dtau), ("omega", v.domega)):
            def loss(delta):
                args = {**PARAMS, key: PARAMS[key]+delta}
                return np.sum(g * batch.rotate(x, **args))
            self.assertAlmostEqual((loss(1e-5)-loss(-1e-5))/2e-5, expected, places=6)
