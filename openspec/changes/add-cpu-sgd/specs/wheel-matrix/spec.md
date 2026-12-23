## ADDED Requirements
### Requirement: Offline native artifact matrix
The release candidate SHALL pass every pair of platform and CPython version in matrix.json with both NumPy pins, two clean builds and an sdist rebuild before any staging approval.

#### Scenario: Unsupported ABI
- **WHEN** a toolchain cannot build a listed ABI or a wheel fails import
- **THEN** block release pending a tested dependency upgrade or explicitly approved support change
