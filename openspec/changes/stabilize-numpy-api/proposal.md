## Why
The existing rotate implementation covers the numerical core and basic input checks. State parsing still relies on implicit extension conversions. Callers need predictable errors, typed results and a direct way to resume from a row.

## What Changes
- Keep rotate as the only public operation and preserve dtype and signature.
- Define real scalar, initial state and invalid input semantics.
- Verify the installed package with static type checks and executable streaming examples.

## Impact
- Affected specs: numpy-api
- Affected code: Python package, integration tests, documentation and CI. No changes to the recurrence.
