## Decisions
Use protocol C with a registered timing amendment. Retain one individual call per backend per pair for equal counts. Also estimate steady-state means using separately calibrated groups targeting at least 10 ms **per backend**. With a microsecond native call and a Python loop over thousands of tensor operations, the same group size would multiply already long calls by thousands. Never compare unnormalized totals. Retain both series and label percentile units.

Use disjoint CPU affinity per independent worker and one thread per implementation. No concurrent work within a pair. Report co-tenancy. Fresh Linux child processes isolate memory by backend and phase. Compare materialized states and all four adjoints before timing. Never infer training speed or device performance.
