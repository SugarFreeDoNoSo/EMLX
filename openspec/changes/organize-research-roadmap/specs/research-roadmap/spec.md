## ADDED Requirements

### Requirement: Evidence for milestone status
The project SHALL maintain one status table and link every completed entry to reproducible evidence.

#### Scenario: Historical comparison
- **WHEN** a reader follows the archived paired results
- **THEN** both implementations, their recurrence and the limits of inference are explicit

### Requirement: Comparable native measurements
The measurement plan SHALL define equivalent workloads, numerical gates, resource accounting and raw records before native timing.

#### Scenario: Invalid comparison
- **WHEN** algorithms, I/O, arithmetic or gradient semantics differ or parity fails
- **THEN** the report excludes the case from comparative speed claims and records the reason

### Requirement: Gradient continuity
The plan SHALL distinguish the vector reference from scalar injection and include a negative control.

#### Scenario: Split loss
- **WHEN** the final block depends on the previous state
- **THEN** the full gradient must match the stitched result with its boundary cotangent and the detached control must detect a discrepancy
