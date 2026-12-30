"""Independent CPU rotation streams in (batch, channel, time) order."""
from typing import Callable, cast

import numpy as np
from numpy.typing import NDArray

from . import RotationGrad, _native, _Real, _scalar, _T

__all__ = ["rotate", "rotate_backward"]


def _array(x: NDArray[_T], name: str) -> None:
    if not isinstance(x, np.ndarray) or isinstance(x, np.ma.MaskedArray):
        raise TypeError(f"{name} must be an unmasked NumPy array")
    if x.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise TypeError(f"{name} requires native float32 or float64")
    if not x.flags.aligned or not x.flags.c_contiguous:
        raise ValueError(f"{name} must be aligned and C-contiguous")


def _streams(x: NDArray[_T], trace: bool) -> None:
    _array(x, "states" if trace else "x")
    if x.ndim != (4 if trace else 3) or (trace and x.shape[-1] != 2):
        raise ValueError("expected (B,C,N,2)" if trace else "expected (B,C,N)")
    if not x.shape[0] or not x.shape[1]:
        raise ValueError("batch and channel counts must be positive")


def _match(x: NDArray[_T], ref: NDArray[_T], shape: tuple[int, ...], name: str) -> None:
    _array(x, name)
    if x.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if x.dtype != ref.dtype:
        raise TypeError(f"{name} must have matching dtype")


def _boundary(x: NDArray[_T] | None, ref: NDArray[_T], name: str) -> NDArray[_T]:
    shape = (*ref.shape[:2], 2)
    if x is None:
        return np.zeros(shape, dtype=ref.dtype).reshape(-1, 2)
    _match(x, ref, shape, name)
    return x.reshape(-1, 2)


def rotate(x: NDArray[_T], *, tau: _Real, omega: _Real,
           initial: NDArray[_T] | None = None) -> NDArray[_T]:
    """Map (B,C,N) to (B,C,N,2) with shared scalars and optional (B,C,2) initial.

    Arrays must be aligned C-contiguous native float32 or float64 of one dtype.
    Omitted states are zero. Empty time is allowed. No implicit input copies.
    """
    _streams(x, False)
    kernel = cast(Callable[..., NDArray[_T]],
                  _native.batch32 if x.dtype == np.float32 else _native.batch64)
    values = kernel(x.reshape(-1), _scalar(tau, "tau"), _scalar(omega, "omega"),
                    _boundary(initial, x, "initial"))
    return values.reshape(*x.shape, 2)


def rotate_backward(states: NDArray[_T], grad: NDArray[_T], *, tau: _Real, omega: _Real,
                    initial: NDArray[_T] | None = None,
                    terminal: NDArray[_T] | None = None) -> RotationGrad[_T]:
    """Manual VJP for matching (B,C,N,2) states and local gradients.

    Both boundaries have shape (B,C,2), default zero. Empty time passes terminal
    through unchanged. Parameter derivatives sum all streams in FP64.
    """
    _streams(states, True)
    _match(grad, states, states.shape, "grad")
    kernel = cast(Callable[..., tuple[NDArray[_T], NDArray[_T], float, float]],
                  _native.batch_reverse32 if states.dtype == np.float32
                  else _native.batch_reverse64)
    dx, dh, dt, dw = kernel(states.reshape(-1, 2), grad.reshape(-1, 2),
                            _scalar(tau, "tau"), _scalar(omega, "omega"),
                            _boundary(initial, states, "initial"),
                            _boundary(terminal, states, "terminal"))
    return RotationGrad(dx.reshape(states.shape[:-1]), dh.reshape(*states.shape[:2], 2), dt, dw)
