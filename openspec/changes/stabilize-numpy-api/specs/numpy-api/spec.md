## ADDED Requirements
### Requirement: Typed rotation
rotate SHALL accept an aligned native C-contiguous float32 or float64 NumPy vector and return an independent writable C-contiguous (N,2) trace of the same dtype.

#### Scenario: Layout and types
- **WHEN** a caller passes a masked array or unsupported dtype
- **THEN** raise TypeError before reading the data

#### Scenario: Non-contiguous input
- **WHEN** rank, alignment or C contiguity fails
- **THEN** raise ValueError without copying the vector

### Requirement: Streaming
The function SHALL accept a pair of real values as a tuple, list or one-dimensional NumPy array, defaulting to zeros.

#### Scenario: Chunk boundaries
- **WHEN** callers pass the previous final row and keep it through empty chunks
- **THEN** concatenation matches a single call exactly for both supported dtypes

#### Scenario: Parameter errors
- **WHEN** tau, omega or either state component is boolean, complex or nonnumeric
- **THEN** raise TypeError with the parameter name

#### Scenario: Invalid values
- **WHEN** tau is nonpositive, either coefficient parameter is nonfinite or state shape differs from (2,)
- **THEN** raise ValueError even for empty input
