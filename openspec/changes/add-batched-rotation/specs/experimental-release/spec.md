## ADDED Requirements
### Requirement: Experimental release gate
The maintainer SHALL block publication until M11 and M10 parity, owner-approved distinct distribution and import, PEP 440 version, Apache-2.0 metadata, documentation, reproducible locked sdist and native wheels, isolated pip tests and CI pass on every supported Python on Linux, macOS and Windows.

#### Scenario: Staging
- **WHEN** release artifacts pass local and CI checks
- **THEN** use owner-controlled TestPyPI and PyPI projects with separate protected trusted publishers and no repository secrets, verify staging installation and require explicit approval for production

#### Scenario: Missing sponsor profile
- **WHEN** the owner has no verified active sponsorship URL
- **THEN** leave FUNDING.yml absent and keep only a draft
