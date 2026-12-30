## Why
The scalar CPU trace needs an explicit vector-Jacobian product before comparisons or training. Streaming callers must preserve dependencies across boundaries.

## What Changes
- Add Rust reverse accumulation and typed NumPy rotate_backward without changing rotate.
- Check the installed extension against independent derivatives, central differences and PyTorch.

## Impact
- Affected specs: rotation-vjp
- Affected code: core, PyO3, Python package, validation and docs. No runtime Torch dependency.
