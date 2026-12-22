## Decisions
Keep the public function small. Validate in Python before entering PyO3. Accept a tuple, list or NumPy row for the two state values. Convert just those scalars. An empty chunk has no final row, so the caller retains its state. Preserve nonfinite sample and state propagation. Reject masks to prevent silent data loss.

## Compatibility
Reject booleans, complex values and array-valued parameters even where float conversion used to work. Restrict state containers to documented forms. Preserve valid dev1 calls. Keep py.typed and add native signatures for internal checking.

## Scope
CPU only. No automatic differentiation, training, device support or timing.
