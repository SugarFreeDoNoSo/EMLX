## ADDED Requirements
### Requirement: Exact native reproducibility
The native matrix SHALL compare original wheel bytes for both clean builds and preserve installation and validation on every target.

#### Scenario: Divergent PE or ZIP metadata
- **WHEN** even one byte differs
- **THEN** report differing archive members and relevant PE fields and fail the required comparison without rewriting either wheel

#### Scenario: Windows control
- **WHEN** CPython 3.10 runs on MSVC
- **THEN** measure an additional untreated pair separately from the required deterministic pair
