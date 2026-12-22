## Why
Expose the existing two-component CPU rotation to NumPy while preserving the independent Rust core and the published structure of the 0.1.0 snapshot.

## What Changes
- Add a private, provisional PyO3 crate and a typed Python package built by Maturin.
- Separate integration checks, mathematical references, examples and future benchmarks.
- Require clean installation, numerical parity and complexity below ten in CI.

## Impact
- Affected specs: cpu-rotation
- Affected code: Cargo workspace membership and lock, packaging, CI and docs.
