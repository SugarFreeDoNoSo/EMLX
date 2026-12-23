## ADDED Requirements
### Requirement: Gate on parity
The harness SHALL compare the same scalar recurrence and manual VJP using the installed wheel and one-thread CPU tensors before measurement.

#### Scenario: Mismatched derivative
- **WHEN** a result fails protocol G or is nonfinite
- **THEN** stop before timing that case

### Requirement: Auditable CPU samples
A report SHALL identify inputs, timing units, memory scope, threads, versions and limitations.

#### Scenario: Complete grid
- **WHEN** reporting protocol C
- **THEN** cover six lengths, two precisions, three seeds, thirty balanced pairs per phase and separate process memory records

#### Scenario: Different group sizes
- **WHEN** calibrated groups differ
- **THEN** preserve equal-count individual samples, report group divisors and calculate percentiles separately
