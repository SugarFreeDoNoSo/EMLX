import unittest

import numpy as np
from eml_recurrence import batch, training


class TrainingTests(unittest.TestCase):
    def test_step(self):
        for dtype in (np.float64, np.float32):
            x = np.ones((2, 3, 8), dtype=dtype)
            y = batch.rotate(x, tau=6., omega=.2)
            x.flags.writeable = y.flags.writeable = False
            step = training.sgd_step(x, y, tau=4., omega=.43)
            self.assertEqual(step.loss, training.loss(x, y, tau=4., omega=.43))
            self.assertEqual(step.tau, 4. - .01*step.dtau)
            self.assertEqual(step.omega, .43 - .01*step.domega)
            self.assertLess(training.loss(x, y, tau=step.tau, omega=step.omega), step.loss)
            self.assertEqual(training.loss(x, y, tau=6., omega=.2), 0.)

    def test_finite_difference(self):
        x = np.random.default_rng(2026).normal(size=(4, 32, 257))
        y = batch.rotate(x, tau=6., omega=.2)
        params = dict(tau=4., omega=.43)
        step = training.sgd_step(x, y, **params)
        for key, expected in (("tau", step.dtau), ("omega", step.domega)):
            h = 1e-6*max(1., abs(params[key]))
            def objective(delta):
                return training.loss(x, y, **{**params, key: params[key]+delta})
            np.testing.assert_allclose((objective(h)-objective(-h))/(2*h), expected,
                                       rtol=1e-5, atol=1e-7)

    def test_rejections(self):
        x = np.ones((1, 1, 8))
        y = np.zeros((1, 1, 8, 2))
        params = dict(tau=4., omega=.01)
        for rate in (0., -1., np.nan, np.inf, 1e9):
            with self.assertRaises(ValueError):
                training.sgd_step(x, y, lr=rate, **params)
        with self.assertRaises(TypeError):
            training.sgd_step(x, y.astype(np.float32), **params)
        with self.assertRaises(ValueError):
            training.loss(x, y[:, :, :-1], **params)
        with self.assertRaises(ValueError):
            training.loss(x[:, :, :0], y[:, :, :0], **params)
        with self.assertRaises(ValueError):
            training.loss(x, y + np.nan, **params)
