"""Check the installed package with mypy --strict."""
import numpy as np
from numpy.typing import NDArray
from eml_recurrence import rotate

x32: NDArray[np.float32] = np.zeros(4, dtype=np.float32)
x64: NDArray[np.float64] = np.zeros(4, dtype=np.float64)
a: NDArray[np.float32] = rotate(x32, tau=4, omega=np.float32(0))
b: NDArray[np.float64] = rotate(x64, tau=4, omega=0, initial=a[-1])
# An unused ignore means the checker stopped rejecting a bad call or assignment.
result = rotate(x32, tau=4, omega=0)
bad: NDArray[np.float64] = result  # type: ignore[assignment]
rotate(np.zeros(2, dtype=np.int32), tau=4, omega=0)  # type: ignore[type-var]

from eml_recurrence import RotationGrad, rotate_backward

vjp: RotationGrad[np.float32] = rotate_backward(a, a, tau=4, omega=0)
dx: NDArray[np.float32] = vjp.dx
carry: NDArray[np.float32] = vjp.dinitial

from eml_recurrence import batch

streams: NDArray[np.float32] = batch.rotate(x32.reshape(1, 1, -1), tau=4, omega=0)
adjoints: RotationGrad[np.float32] = batch.rotate_backward(streams, streams, tau=4, omega=0)

from eml_recurrence import add

sum32: NDArray[np.float32] = add(x32, x32)
sum64: NDArray[np.float64] = add(x64, x64)
add(x32, x64)  # type: ignore[type-var]
