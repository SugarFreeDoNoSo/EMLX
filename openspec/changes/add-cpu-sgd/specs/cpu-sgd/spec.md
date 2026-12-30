## ADDED Requirements
### Requirement: Shared rotation SGD
The package SHALL compute loss, both parameter gradients and an out-of-place update for finite matched M11 inputs and targets.

#### Scenario: Numerical integration
- **WHEN** three seeds run 100 updates on both T lengths and two batch fixtures in both dtypes
- **THEN** the initial G check passes and all losses, gradients and updated parameters stay finite and meet T relative-plus-absolute limits

#### Scenario: Invalid step
- **WHEN** a sequence is empty, the step is nonpositive or the new decay leaves its domain
- **THEN** reject the operation without modifying inputs
