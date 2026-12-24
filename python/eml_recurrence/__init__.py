"""CPU rotation for NumPy."""
from dataclasses import dataclass
from importlib.metadata import version
from typing import Any, TypeAlias, TypeVar, cast, Callable, Generic

import numpy as np
from numpy.typing import NDArray

from . import _native

__version__ = version("eml-recurrence")
__all__ = ["rotate", "rotate_backward", "RotationGrad", "add"]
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


def _state(initial: _State, name: str = "initial") -> tuple[float, float]:
    if not isinstance(initial, (tuple, list, np.ndarray)) or isinstance(initial, np.ma.MaskedArray):
        raise TypeError(f"{name} must be a tuple, list or unmasked NumPy array")
    if isinstance(initial, np.ndarray):
        if initial.shape != (2,):
            raise ValueError(f"{name} must have shape (2,)")
        if initial.dtype.kind not in "iuf":
            raise TypeError(f"{name} must have a real numeric dtype")
    if len(initial) != 2:
        raise ValueError(f"{name} must contain two components")
    return _scalar(initial[0], f"{name}[0]"), _scalar(initial[1], f"{name}[1]")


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


@dataclass(frozen=True, eq=False)
class RotationGrad(Generic[_T]):
    """Input and initial-state adjoints plus FP64 parameter derivatives."""

    dx: NDArray[_T]
    dinitial: NDArray[_T]
    dtau: float
    domega: float


def _matrix(value: NDArray[_T], name: str) -> None:
    if not isinstance(value, np.ndarray) or isinstance(value, np.ma.MaskedArray):
        raise TypeError(f"{name} must be an unmasked NumPy array")
    if value.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise TypeError(f"{name} must have native float32 or float64 dtype")
    if value.ndim != 2 or value.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2)")
    if not value.flags.c_contiguous or not value.flags.aligned:
        raise ValueError(f"{name} must be C-contiguous and aligned")


def rotate_backward(
    states: NDArray[_T],
    grad: NDArray[_T],
    *,
    tau: _Real,
    omega: _Real,
    initial: _State = (0.0, 0.0),
    terminal: _State = (0.0, 0.0),
) -> RotationGrad[_T]:
    """Differentiate a saved rotate trace with matching forward arguments.

    states and grad are aligned C-contiguous (N, 2) arrays of the same
    native float32 or float64 dtype. grad contains local row derivatives.
    terminal adds only the downstream derivative of the final state.
    Pass the next chunk's dinitial here. Empty chunks pass terminal through.

    Returns dx (N,), dinitial (2,) and scalar dtau and domega.
    Raises TypeError for unsupported types and ValueError for invalid
    shapes, layout or parameter domain. Trace provenance is caller-owned.
    """
    _matrix(states, "states")
    _matrix(grad, "grad")
    if states.dtype != grad.dtype:
        raise TypeError("states and grad must have identical dtype")
    if states.shape != grad.shape:
        raise ValueError("states and grad must have identical shape")
    kernel = cast(
        Callable[
            [NDArray[_T], NDArray[_T], float, float, tuple[float, float], tuple[float, float]],
            tuple[NDArray[_T], NDArray[_T], float, float],
        ],
        _native.backward32 if states.dtype == np.float32 else _native.backward64,
    )
    result = kernel(
        states, grad, _scalar(tau, "tau"), _scalar(omega, "omega"),
        _state(initial), _state(terminal, "terminal"),
    )
    return RotationGrad(*result)


def add(x: NDArray[_T], y: NDArray[_T]) -> NDArray[_T]:
    """Sum equal-shaped CPU arrays into a fresh writable ndarray.

    Both inputs must be plain aligned C-contiguous ndarrays of the same
    native float32 or float64 dtype. Empty and rank-zero arrays are valid.
    Raises TypeError for unsupported types and ValueError for shape or layout.
    No broadcasting, casting, output argument or input mutation.
    """
    for operand in (x, y):
        if type(operand) is not np.ndarray:
            raise TypeError("expected plain numpy.ndarray operands")
        if operand.dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise TypeError("expected native float32 or float64")
        if not operand.flags.c_contiguous or not operand.flags.aligned:
            raise ValueError("operands must be C-contiguous and aligned")
    if x.dtype != y.dtype:
        raise TypeError("operands must have the same dtype")
    if x.shape != y.shape:
        raise ValueError("operands must have the same shape")
    kernel = cast(
        Callable[[NDArray[_T], NDArray[_T]], NDArray[_T]],
        _native.add32 if x.dtype == np.float32 else _native.add64,
    )
    return kernel(x.reshape(-1), y.reshape(-1)).reshape(x.shape)
