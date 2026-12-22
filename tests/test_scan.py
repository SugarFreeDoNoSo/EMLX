"""CPU checks for the block scan and its reverse pass."""
import unittest

import numpy as np

from reference import emlx_scan as ref


class ScanTests(unittest.TestCase):
    def test_forward_and_backward_across_block_boundaries(self):
        # A single step, both sides of a block boundary and partial tails
        # in the third and fifth blocks exercise padding and prefix composition.
        for steps in (1, 255, 256, 257, 513, 1025):
            data = ref.make_data(steps, 8)
            expected = ref.evaluate(ref.serial, data, np.float64)
            for dtype, tol in ((np.float64, 1e-10), (np.float32, 1e-4)):
                actual = ref.evaluate(ref.scan, data, dtype)
                for name, result, target in zip(("y", "dx", "dp"), actual, expected):
                    with self.subTest(steps=steps, dtype=dtype, result=name):
                        self.assertEqual(result.shape, target.shape)
                        error = np.linalg.norm(result - target)
                        self.assertLessEqual(error, tol * max(np.linalg.norm(target), 1.0))

    def test_impulse_crossing_boundary(self):
        # The impulse is at the last position of block one. At step 257
        # the loss is c*(a*a + b) + d*a, giving exact gradients by hand.
        x = np.zeros((258, 1))
        dy = np.zeros_like(x)
        x[255] = dy[257] = 1
        params = np.array([[0.5], [0.0], [1.0], [0.0]])
        y, dx, dp = ref.evaluate(ref.scan, (x, dy, *params), np.float64)
        np.testing.assert_array_equal(y[:255], 0)
        np.testing.assert_array_equal(y[255:, 0], [1, 0.5, 0.25])
        np.testing.assert_array_equal(dx[255:, 0], [0.25, 0.5, 1])
        np.testing.assert_array_equal(dp[:, 0], [1, 1, 0.25, 0.5])

    def test_input_and_parameter_gradients_by_finite_differences(self):
        ref.check_gradients()


if __name__ == "__main__":
    unittest.main()
