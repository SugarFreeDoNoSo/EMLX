## ADDED Requirements
### Requirement: Exact artifact identity
The matrix SHALL retain one canonical sdist, twenty first-tested wheels and a SHA-256 manifest bound to the checked-out revision only after every required check succeeds.

#### Scenario: Incomplete evidence
- **WHEN** a cell is missing or a digest or target differs
- **THEN** collection fails or stays blocked

### Requirement: Offline promotion check
The verifier SHALL require identical staging filenames, sizes and digests without rebuilding or publishing.

#### Scenario: Staging mismatch
- **WHEN** a file is yanked, altered or unexpected
- **THEN** verification fails
