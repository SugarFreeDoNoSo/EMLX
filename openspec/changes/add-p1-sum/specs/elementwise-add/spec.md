## ADDED Requirements
### Requirement: CPU array addition
The public add(x, y) SHALL return a new writable NumPy array of the same shape and dtype for equal-shaped aligned C-contiguous plain ndarrays of matching native float32 or float64.

#### Scenario: Empty or rank zero
- **WHEN** both operands have shape (2, 0) or both have shape ()
- **THEN** the returned array preserves that shape and neither input is modified

#### Scenario: Invalid inputs
- **WHEN** types differ, a scalar is passed or unsupported options are requested
- **THEN** raise TypeError without conversion

#### Scenario: Invalid layout
- **WHEN** shapes differ or an input is unaligned or non-C-contiguous
- **THEN** raise ValueError without broadcasting or copying
