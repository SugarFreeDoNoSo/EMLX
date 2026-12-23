## ADDED Requirements
### Requirement: Explicit CPU reverse
rotate_backward SHALL consume two aligned C-contiguous native arrays (N,2) with equal FP32 or FP64 dtype and matching forward parameters. It SHALL return dx and dinitial in trace precision and dtau and domega accumulated in FP64.

#### Scenario: Protocol G
- **WHEN** local row cotangents and a separate downstream seed are supplied
- **THEN** the four groups match central differences and independent references under protocol G

#### Scenario: Invalid contract
- **WHEN** dtype, shape, layout or parameter domain is invalid
- **THEN** reject type mismatches with TypeError and invalid shapes, layout or domain with ValueError

### Requirement: Streaming
The reverse pass SHALL add every local cotangent exactly once.

#### Scenario: Empty chunk
- **WHEN** zero rows receive a nonzero terminal seed
- **THEN** return empty dx, the seed unchanged in state precision and two zero parameter derivatives

#### Scenario: Split loss
- **WHEN** passing the next chunk's dinitial as terminal and summing shared parameter gradients
- **THEN** match the full VJP and detect omission using the scalar detach fixture
