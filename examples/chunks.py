"""Continue from a NumPy row, keeping the previous state across empty chunks."""
import numpy as np
from numpy.typing import NDArray
from eml_recurrence import rotate

x = np.arange(8, dtype=np.float32)
state: NDArray[np.float32] = np.array([1.0, -0.25], dtype=np.float32)
parts = []
for chunk in (x[:3], x[3:3], x[3:]):
    rows = rotate(chunk, tau=128, omega=0.1, initial=state)
    if len(rows):
        state = rows[-1].copy()  # Retain just two values after discarding a trace.
    parts.append(rows)

whole = rotate(x, tau=128, omega=0.1, initial=(1.0, -0.25))
np.testing.assert_array_equal(np.concatenate(parts), whole)
print("Final state", state)
