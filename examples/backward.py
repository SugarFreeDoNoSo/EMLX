"""Differentiate half the squared trace norm through two consecutive blocks."""
import numpy as np
from emlx_local_lab import rotate, rotate_backward

x = np.array([0.3, 0.6, -0.2, 0.1, 1.1], dtype=np.float64)
tau = 4.0
omega = 0.43
left = rotate(x[:2], tau=tau, omega=omega)
right = rotate(x[2:], tau=tau, omega=omega, initial=left[-1])

# The local derivative of half the squared norm is the trace itself.
tail = rotate_backward(right, right, tau=tau, omega=omega, initial=left[-1])
head = rotate_backward(left, left, tau=tau, omega=omega, terminal=tail.dinitial)
dx = np.concatenate((head.dx, tail.dx))
print(dx, head.dinitial, head.dtau + tail.dtau, head.domega + tail.domega)
