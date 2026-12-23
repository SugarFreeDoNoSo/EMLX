## ADDED Requirements
### Requirement: Traceable Python inventory
The catalog SHALL map every Python entry of the locked references to a searchable record and separately disclose other domains, runtime additions and unresolved lookups.

#### Scenario: Callable data
- **WHEN** a Python data entry resolves to a callable object
- **THEN** preserve the source role and count the public callable

#### Scenario: Alias group
- **WHEN** documented aliases or identical callable objects have multiple names
- **THEN** retain those names and evidence and count one representative per library

#### Scenario: Version drift
- **WHEN** an upstream inventory digest differs
- **THEN** stop regeneration until the snapshot is reviewed

### Requirement: Independent parity dimensions
The roadmap SHALL separate API, numerical, backend and performance verification and expose denominators by library and category.

#### Scenario: Narrow equivalence
- **WHEN** the package exercises only a special case
- **THEN** record the limitation and test evidence without crediting full parity
