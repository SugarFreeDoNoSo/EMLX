"""Single-channel CPU rotation for NumPy."""
from importlib.metadata import version
from typing import Any, TypeAlias, TypeVar, cast, Callable

import numpy as np
from numpy.typing import NDArray

from . import _native

__version__ = version("emlx-local-lab")
__all__ = ["rotate"]
_T = TypeVar("_T", np.float32, np.float64)
_Real: TypeAlias = float | np.integer[Any] | np.floating[Any]
_State: TypeAlias = tuple[_Real, _Real] | list[_Real] | NDArray[np.integer[Any] | np.floating[Any]]


def _validate(x: NDArray[_T]) -> None:
    if not isinstance(x, np.ndarray) or isinstance(x, np.ma.MaskedArray):
        raise TypeError("x must be an unmasked NumPy array")
    if x.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise TypeError("x must have native float32 or float64 dtype")
    if x.ndim != 1:
        raise ValueError("x must have shape (N,)")
    if not x.flags.c_contiguous or not x.flags.aligned:
        raise ValueError("x must be C-contiguous and aligned")


def _scalar(value: object, name: str) -> float:
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.timedelta64)
    ):
        return float(value)
    raise TypeError(f"{name} must be a real scalar")


def _state(initial: _State) -> tuple[float, float]:
    if not isinstance(initial, (tuple, list, np.ndarray)) or isinstance(initial, np.ma.MaskedArray):
        raise TypeError("initial must be a tuple, list or unmasked NumPy array")
    if isinstance(initial, np.ndarray):
        if initial.shape != (2,):
            raise ValueError("initial must have shape (2,)")
        if initial.dtype.kind not in "iuf":
            raise TypeError("initial must have a real numeric dtype")
    if len(initial) != 2:
        raise ValueError("initial must contain two components")
    return _scalar(initial[0], "initial[0]"), _scalar(initial[1], "initial[1]")


def rotate(
    x: NDArray[_T],
    *,
    tau: _Real,
    omega: _Real,
    initial: _State = (0.0, 0.0),
) -> NDArray[_T]:
    """Apply a damped CPU rotation and add each sample to its real part.

    Parameters
    ----------
    x : ndarray, shape (N,)
        Native float32 or float64, C-contiguous and aligned. Read-only
        arrays are accepted. The samples are borrowed without copying.
    tau : real scalar
        Positive finite decay time in steps.
    omega : real scalar
        Finite angle in radians per step.
    initial : tuple, list or ndarray, shape (2,), optional
        Real and imaginary components before the first sample. Default
        is zero. Pass the last row of a nonempty result to continue.

    Returns
    -------
    ndarray, shape (N, 2)
        Independent writable C-contiguous post-step states, same dtype
        as x. An empty input returns no rows and leaves the caller's
        state unchanged. Nonfinite samples and states follow IEEE arithmetic.

    Raises
    ------
    TypeError
        Unsupported types, masks or dtypes.
    ValueError
        Invalid shape, layout, decay time or angle.
    """
    _validate(x)
    decay = _scalar(tau, "tau")
    angle = _scalar(omega, "omega")
    state = _state(initial)
    # dtype validation above guarantees that the selected kernel preserves _T.
    kernel = cast(
        Callable[[NDArray[_T], float, float, tuple[float, float]], NDArray[_T]],
        _native.rotate32 if x.dtype == np.float32 else _native.rotate64,
    )
    return kernel(x, decay, angle, state)
