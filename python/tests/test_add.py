import unittest

import numpy as np

from eml_recurrence import add


class Addition(unittest.TestCase):
    def test_numpy(self):
        rng = np.random.default_rng(2026)
        for dtype in (np.float32, np.float64):
            for shape in ((), (0,), (2, 0, 3), (1,), (257,), (2, 3, 7)):
                x = rng.standard_normal(shape).astype(dtype)
                y = rng.standard_normal(shape).astype(dtype)
                x.flags.writeable = False
                expected = np.add(x, y)
                actual = add(x, y)
                self.assertIs(type(actual), np.ndarray)
                self.assertEqual(actual.shape, shape)
                self.assertEqual(actual.dtype, x.dtype)
                self.assertTrue(actual.flags.writeable and actual.flags.c_contiguous)
                self.assertFalse(np.shares_memory(actual, x))
                self.assertFalse(np.shares_memory(actual, y))
                np.testing.assert_array_equal(actual, expected)

    def test_alias_and_special_values(self):
        for dtype in (np.float32, np.float64):
            x = np.array([-0., 0., np.nan, np.inf, -np.inf, np.finfo(dtype).max], dtype)
            with np.errstate(over="ignore"):
                expected = np.add(x, x)
            actual = add(x, x)
            np.testing.assert_array_equal(actual, expected)
            self.assertTrue(np.signbit(actual[0]))
            actual.fill(1)
            self.assertTrue(np.isnan(x[2]))

    def test_types(self):
        x = np.ones(2)
        for bad in (1., np.float64(1), [1, 2], x.astype(np.float32), x.astype(int),
                    x.astype(np.float16), np.ma.array(x), x.astype(x.dtype.newbyteorder())):
            self.assertRaises(TypeError, add, x, bad)
        for key in ("alpha", "out", "where", "dtype"):
            self.assertRaises(TypeError, add, x, x, **{key: x})

    def test_shapes_and_layout(self):
        x = np.ones((2, 3))
        for bad in (x.reshape(3, 2), x[:1], np.array(1.), x[:, ::-1],
                    np.asfortranarray(x), np.ndarray(x.shape, buffer=bytearray(49), offset=1)):
            self.assertRaises(ValueError, add, bad, x)
        self.assertRaises(ValueError, add, np.empty((0, 2)), np.empty((0, 3)))
