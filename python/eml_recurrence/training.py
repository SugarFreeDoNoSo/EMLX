"""CPU training of shared rotation parameters with a fixed squared-error objective."""
import math
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from . import _Real, _T, _scalar, batch


class Step(NamedTuple):
    """Pre-update training loss and gradients, then updated shared parameters."""

    loss: float
    dtau: float
    domega: float
    tau: float
    omega: float


def _residual(x: NDArray[_T], target: NDArray[_T], tau: float,
              omega: float) -> tuple[NDArray[_T], NDArray[_T], float]:
    h = batch.rotate(x, tau=tau, omega=omega)
    batch._match(target, h, h.shape, "target")
    if not x.size:
        raise ValueError("training requires a nonempty sequence")
    diff = h - target
    value = float(np.sum(np.square(diff, dtype=np.float64))) / (2 * x.size)
    if not math.isfinite(value):
        raise ValueError("nonfinite loss")
    return h, diff, value


def loss(x: NDArray[_T], target: NDArray[_T], *, tau: _Real, omega: _Real) -> float:
    """Sum squared residuals over both components divided by 2*B*C*N."""
    return _residual(x, target, _scalar(tau, "tau"), _scalar(omega, "omega"))[2]


def sgd_step(x: NDArray[_T], target: NDArray[_T], *, tau: _Real, omega: _Real,
             lr: _Real = 0.01) -> Step:
    """One out-of-place SGD update with zero initial state and no momentum.

    x (B,C,N) and target (B,C,N,2) must follow the batch layout and dtype.
    Pass the returned tau and omega into the next call. Invalid domains,
    empty time, nonfinite loss or invalid proposed parameters raise ValueError.
    """
    t, w, rate = _scalar(tau, "tau"), _scalar(omega, "omega"), _scalar(lr, "lr")
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("lr must be positive and finite")
    h, diff, value = _residual(x, target, t, w)
    g = batch.rotate_backward(h, diff / float(x.size), tau=t, omega=w)
    new_t, new_w = t - rate*g.dtau, w - rate*g.domega
    if new_t <= 0 or not math.isfinite(new_t) or not math.isfinite(new_w):
        raise ValueError("invalid parameter update")
    return Step(value, g.dtau, g.domega, new_t, new_w)
