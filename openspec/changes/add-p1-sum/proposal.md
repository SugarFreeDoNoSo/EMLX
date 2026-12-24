## Why
P1 needs a small, independently testable binary operation using the M4 NumPy boundary.

## What Changes
Expose eml_recurrence.add with equal shapes and native FP32 or FP64 on CPU. Record only partial functional overlap with three catalog entries.

## Impact
Additive API under Apache-2.0. No distribution changes. NumPy and PyTorch provide test oracles. No upstream code is copied.
