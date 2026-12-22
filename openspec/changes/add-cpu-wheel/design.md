## Context
The 0.1.0 Rust core already rotates both components using the same previous state. Preserve that arithmetic to avoid slow-frequency drift from scalar reformulation.

## Decisions
Use a separate binding crate depending on emlx-core, PyO3 and rust-numpy. A typed Python function rotate(x, *, tau, omega, initial=(0., 0.)) validates a native aligned C-contiguous vector and returns all post-input states. Reject implicit copies. Precompute coefficients in f64 and round once for f32. Allocate the output once in Rust and transfer ownership to NumPy.

## Risks
FP32 rounding accumulates. Gate absolute error across every step including near zeros. A full trace uses linear space. The extension holds the GIL. Local names and platform wheels are provisional.

## Non-goals
No publishing, autograd, GPU, training or timing claims.
