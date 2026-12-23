"""One shared rotation, two batches and three independent channels."""
import numpy as np
from emlx_local_lab import batch

x = np.ones((2, 3, 257), dtype=np.float32)
h = batch.rotate(x, tau=6.0, omega=0.2)
grad = batch.rotate_backward(h, np.ones_like(h), tau=6.0, omega=0.2)
assert h.shape == (2, 3, 257, 2)
assert grad.dx.shape == x.shape
assert grad.dinitial.shape == (2, 3, 2)
print(grad.dtau, grad.domega)
