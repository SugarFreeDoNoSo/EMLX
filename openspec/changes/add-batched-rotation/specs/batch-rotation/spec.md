## ADDED Requirements
### Requirement: Independent CPU streams
The batch API SHALL preserve dtype and scalar semantics for aligned native C-contiguous FP32 and FP64 arrays with B and C positive and N nonnegative.

#### Scenario: Materialized trace
- **WHEN** X has shape (B,C,N) and initial has shape (B,C,2)
- **THEN** H has shape (B,C,N,2) and every stream matches scalar rotate

#### Scenario: Manual VJP
- **WHEN** matching trace and gradient plus independent initial and terminal states are provided
- **THEN** return per-stream dx and dinitial and the FP64 sums of shared parameter derivatives

#### Scenario: Empty chunk
- **WHEN** N is zero
- **THEN** dx is empty, dinitial equals terminal and both parameter gradients are zero

#### Scenario: Unsupported layout
- **WHEN** a strided input is not C-contiguous
- **THEN** reject it without a silent copy
