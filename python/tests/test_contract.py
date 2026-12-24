import inspect
import unittest

import numpy as np

import eml_recurrence as api
from eml_recurrence import rotate


class ContractTests(unittest.TestCase):
    def test_public_surface(self):
        self.assertEqual(api.__all__, ["rotate", "rotate_backward", "RotationGrad", "add"])
        self.assertEqual(list(inspect.signature(rotate).parameters), ["x", "tau", "omega", "initial"])
        with self.assertRaises(TypeError):
            rotate(np.zeros(1), 1, 0)

    def test_empty_and_single_chunks(self):
        for dtype in (np.float32, np.float64):
            x = np.random.default_rng(7).standard_normal(4097).astype(dtype)
            state = np.array([0.1, -0.2], dtype=dtype)
            whole = rotate(x, tau=4096, omega=0.0005, initial=state)
            parts = []
            for chunk in np.split(x, [0, 1, 5, 5, 4096, 4097]):
                rows = rotate(chunk, tau=4096, omega=0.0005, initial=state)
                if len(rows):
                    state = rows[-1]
                parts.append(rows)
            np.testing.assert_array_equal(np.concatenate(parts), whole)

    def test_state_containers(self):
        for dtype in (np.float32, np.float64):
            x = np.zeros(2, dtype=dtype)
            expected = rotate(x, tau=1, omega=0, initial=(1, 2))
            for state in ([1, 2], np.arange(1, 3), np.array([1., 0., 2.])[::2]):
                actual = rotate(x, tau=np.int64(1), omega=np.float32(0), initial=state)
                np.testing.assert_array_equal(actual, expected)

    def test_ownership(self):
        for dtype in (np.float32, np.float64):
            x = np.ones(2, dtype=dtype)
            state = np.ones(2, dtype=dtype)
            out = rotate(x, tau=2, omega=1, initial=state)
            self.assertTrue(out.flags.c_contiguous and out.flags.writeable)
            out[:] = 0
            np.testing.assert_array_equal(x, np.ones(2))
            np.testing.assert_array_equal(state, np.ones(2))

    def test_bad_states(self):
        x = np.zeros(0)
        for state in (None, "12", (0, True), (1j, 0), np.ones(2, dtype=object), np.ma.array([1, 2])):
            with self.assertRaisesRegex(TypeError, "initial"):
                rotate(x, tau=1, omega=0, initial=state)
        for state in ([], [1], [1, 2, 3], np.zeros(()), np.zeros((2, 1))):
            with self.assertRaisesRegex(ValueError, "initial"):
                rotate(x, tau=1, omega=0, initial=state)

    def test_bad_scalars(self):
        for name in ("tau", "omega"):
            for value in (True, np.bool_(True), 1j, np.complex64(1), "1", np.array(1), np.timedelta64(1)):
                kwargs = dict(tau=1, omega=0)
                kwargs[name] = value
                with self.assertRaisesRegex(TypeError, name):
                    rotate(np.empty(0), **kwargs)

    def test_mask_and_dtype(self):
        for x in (np.ma.array([1.0]), np.ones(2, dtype=np.float16), np.ones(1, dtype=complex)):
            with self.assertRaisesRegex(TypeError, "x"):
                rotate(x, tau=1, omega=0)

    def test_propagation(self):
        y = rotate(np.array([1., np.nan, 2.]), tau=1, omega=0.1)
        self.assertTrue(np.isnan(y[-1]).all())
        z = rotate(np.zeros(1), tau=1, omega=0.1, initial=(np.nan, 1.))
        self.assertTrue(np.isnan(z).all())
