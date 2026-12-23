## Why
M10 must show that a real wheel can train the shared CPU rotation parameters against an independent implementation before any distribution.

## What Changes
- Add a fixed-objective SGD step to the optional training submodule.
- Verify protocol T and independent streams with PyTorch CPU and an FP64 autograd gate.
- Specify offline artifact checks without publication.

## Impact
Keep the provisional import and distribution, Apache-2.0 and scalar and batch APIs. Only the experiment requires torch.
