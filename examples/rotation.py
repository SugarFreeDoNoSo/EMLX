import numpy as np
from eml_recurrence import rotate

x = np.zeros(4, dtype=np.float32)
states = rotate(x, tau=4096, omega=2 * np.pi / 16, initial=(1.0, 0.0))
print(states)
