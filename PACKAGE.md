# EMLX · eml-recurrence

Experimental CPU recurrence library for NumPy backed by Rust. Shared decay and angle, independent streams and a manual reverse pass. Apache-2.0 allows commercial use subject to the license terms.

Installation template for a future release only. Replace the placeholder after verifying the published version on PyPI.

```bash
python -m pip install --only-binary=:all: "eml-recurrence==<VERIFIED_PUBLISHED_VERSION>"
```

```python
import numpy as np
from eml_recurrence import batch, training

x = np.ones((2, 3, 257), dtype=np.float32)
target = batch.rotate(x, tau=6.0, omega=0.2)
step = training.sgd_step(x, target, tau=4.0, omega=0.43)
print(step.loss, step.tau, step.omega)
```

Use aligned C-contiguous float32 or float64 arrays. Inputs are ordered by batch, channel and time. Each output sample has two state components. No automatic differentiation or GPU support. This development build is for local testing.

[Repository](https://github.com/SugarFreeDoNoSo/EMLX) · [Issues](https://github.com/SugarFreeDoNoSo/EMLX/issues)
