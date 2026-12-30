## ADDED Requirements
### Requirement: Owner-selected identity
The experimental package SHALL install under eml-recurrence, expose eml_recurrence with native bindings and use no eml or emlx import.

#### Scenario: Clean installation
- **WHEN** the wheel is installed outside the checkout
- **THEN** the package and native library load from that environment with the same version and license as the built metadata

### Requirement: Offline verification
The matrix SHALL grant only repository read permission and exercise the M10 native targets without upload to a registry.

#### Scenario: Account not confirmed
- **WHEN** a trusted publisher or owner approval is missing
- **THEN** keep uploads disabled on both indexes
