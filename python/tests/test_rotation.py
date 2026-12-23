import cmath
import math
import sys
import unittest
from importlib import metadata
from pathlib import Path

import numpy as np
import eml_recurrence as api
from eml_recurrence import rotate

TYPES = (np.float32, np.float64)


class WheelTests(unittest.TestCase):
    def test_install(self):
        dist = metadata.distribution("eml-recurrence")
        self.assertNotEqual(sys.prefix, sys.base_prefix)
        for module in (api, api._native):
            path = Path(module.__file__).resolve()
            print(path)
            self.assertTrue(path.is_relative_to(Path(sys.prefix).resolve()))
        self.assertEqual(api.__version__, dist.version)
        self.assertEqual(dist.version, "0.1.1.dev6")
        self.assertEqual(dist.metadata["License-Expression"], "Apache-2.0")
        self.assertTrue(any(p.as_posix().endswith("/licenses/LICENSE") for p in dist.files))
        print(dist.name, dist.version, "Apache-2.0", sys.version, np.__version__)

    def test_complex_reference(self):
        for dtype in TYPES:
            x = np.random.default_rng(42).normal(size=1001).astype(dtype)
            x.flags.writeable = False
            y = rotate(x, tau=7, omega=-0.23, initial=(1, -2))
            self.assertEqual(y.dtype, dtype)
            self.assertFalse(np.shares_memory(x, y))
            z = 1 - 2j
            expected = []
            for value in x:
                z = cmath.exp(-1 / 7 - 0.23j) * z + float(value)
                expected.append((z.real, z.imag))
            error = np.max(np.abs(y - expected))
            print(dtype, "complex reference max abs", error)
            self.assertLess(error, 5e-6 if dtype == np.float32 else 1e-13)

    def test_chunks(self):
        for dtype in TYPES:
            x = np.arange(41, dtype=dtype)
            params = dict(tau=18, omega=0.2)
            first = rotate(x[:9], **params)
            second = rotate(x[9:], initial=tuple(first[-1]), **params)
            np.testing.assert_array_equal(np.vstack((first, second)), rotate(x, **params))

    def test_memory(self):
        n = np.arange(1, 32769, dtype=np.float64)
        for dtype in TYPES:
            for w in (math.tau / 16, 0.0005, 0):
                x = np.zeros(n.size, dtype=dtype)
                y = rotate(x, tau=4096, omega=w, initial=(1, 0))
                exact = np.exp(-n / 4096) * np.cos(n * w)
                error = np.max(np.abs(y[:, 0] - exact))
                print(dtype, w, "max abs", error, "last", y[-1, 0], exact[-1])
                self.assertLess(error, 1e-4 if dtype == np.float32 else 1e-11)

    def test_edges(self):
        for dtype in TYPES:
            empty = rotate(np.empty(0, dtype), tau=1, omega=0)
            self.assertEqual(empty.shape, (0, 2))
            self.assertEqual(empty.dtype, dtype)
            np.testing.assert_array_equal(rotate(np.ones(1, dtype), tau=1, omega=0), [[1, 0]])

    def test_input_errors(self):
        for x in ([0], np.arange(2), np.ones(3, ">f8" if np.little_endian else "<f8")):
            with self.assertRaises(TypeError):
                rotate(x, tau=1, omega=0)
        unaligned = np.ndarray(2, dtype="f4", buffer=bytearray(9), offset=1)
        for x in (np.array(1.), np.ones((1, 2)), np.ones(4)[::2], np.ones(3)[::-1], unaligned):
            with self.assertRaises(ValueError):
                rotate(x, tau=1, omega=0)

    def test_parameters(self):
        for tau, omega in [(0, 1), (-1, 1), (np.inf, 1), (np.nan, 1), (1, np.inf), (1, np.nan)]:
            with self.assertRaises(ValueError):
                rotate(np.ones(2), tau=tau, omega=omega)
        with self.assertRaises(ValueError):
            rotate(np.ones(2), tau=1, omega=0, initial=(1,))
