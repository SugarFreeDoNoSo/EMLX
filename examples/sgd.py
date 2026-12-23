"""Fit two shared parameters to synthetic CPU traces."""
import numpy as np
from eml_recurrence import batch, training

rng = np.random.default_rng(2026)
x = rng.normal(size=(4, 32, 257))
target = batch.rotate(x, tau=6., omega=.2)
tau, omega = 4., .43
for _ in range(100):
    step = training.sgd_step(x, target, tau=tau, omega=omega)
    tau, omega = step.tau, step.omega
print(tau, omega, training.loss(x, target, tau=tau, omega=omega))
