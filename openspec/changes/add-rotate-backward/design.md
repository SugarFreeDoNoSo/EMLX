## Decisions
Borrow saved post-step states and local cotangents. Callers supply the matching initial state and parameters. Add each local row once to the incoming adjoint, project its real component to dx, accumulate coefficient derivatives and apply the transpose rotation. Convert coefficient derivatives to tau and omega in FP64. Keep the state adjoint in trace precision. Constant extra space beyond returned dx.

## Risks
The trace cannot prove its own provenance. Passing the last local row as terminal too doubles that contribution. Treat terminal as a separate downstream derivative. Compare against protocol G before any performance work.
