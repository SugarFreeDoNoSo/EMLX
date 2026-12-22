## ADDED Requirements
### Requirement: CPU trace
The installed package SHALL return an independent (N,2) array in the input precision for a native aligned C-contiguous FP32 or FP64 vector.

#### Scenario: Long decay
- **WHEN** 32768 zeros follow initial (1,0), tau 4096 and omega in {2π/16,0.0005,0}
- **THEN** the maximum absolute real error against exp(-n/4096) cos(n omega) is below 1e-4 for FP32 and 1e-11 for FP64

#### Scenario: Invalid input
- **WHEN** the vector has invalid dtype, rank or layout
- **THEN** reject incompatible types with TypeError and rank or layout with ValueError

#### Scenario: Empty input
- **WHEN** N is zero
- **THEN** the result has shape (0,2)

### Requirement: Distribution
The wheel SHALL load from a fresh environment outside the source tree.

#### Scenario: Installed module
- **WHEN** the release wheel is installed
- **THEN** both modules resolve under the environment with matching version and Apache-2.0 license metadata
