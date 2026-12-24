## Decisions
Validate plain aligned C arrays and compare shapes before flattening to views. Rust checks slice lengths and creates an independent vector. Restore the original shape, including rank zero. Reject subclasses to avoid silent mask or dispatch loss. Hold the GIL and borrow inputs read-only.

## Evidence
Require exact equality for ordinary finite results, NaN classification and signed zero tests. Compare both PyTorch call styles. Track only the tested names, without granting aliases or full parity. No speed or gradient claims.
