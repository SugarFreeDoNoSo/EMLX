"""Optional independent FP64 autograd check. See docs/backward.md."""
import unittest

import torch
from test_backward import DTYPES, TAU, cases, compare, native


def torch_reference(x, grad, initial, terminal):
    samples, state, tau, angle = (
        torch.tensor(v, dtype=torch.float64, requires_grad=True)
        for v in (x, initial, TAU, 0.43)
    )
    r = torch.exp(-1 / tau)
    a, b = r * torch.cos(angle), r * torch.sin(angle)
    h = state
    rows = []
    for sample in samples.unbind():
        u, v = h.unbind()
        h = torch.stack((a * u - b * v + sample, b * u + a * v))
        rows.append(h)
    trace = torch.stack(rows) if rows else state.new_empty((0, 2))
    loss = (trace * torch.as_tensor(grad)).sum() + (h * torch.as_tensor(terminal)).sum()
    derivatives = torch.autograd.grad(loss, (samples, state, tau, angle), allow_unused=True)
    result = [trace.detach().numpy()]
    for value, derivative in zip((samples, state, tau, angle), derivatives):
        if derivative is None:
            assert not rows
            derivative = torch.zeros_like(value)
        result.append(derivative.numpy())
    return result


class TorchParity(unittest.TestCase):
    def test_all_cases(self):
        reports = {dtype: {} for dtype in DTYPES}
        for args in cases():
            dtype = args[0].dtype.type
            compare(native(*args), torch_reference(*args), dtype, reports[dtype])
        print(torch.__version__, "FP64 autograd max abs and relative L2", reports)
