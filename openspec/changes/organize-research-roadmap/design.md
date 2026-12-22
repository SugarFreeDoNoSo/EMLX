## Decisions

[ROADMAP](../../../ROADMAP.md) owns milestone IDs, status and evidence. [OpenSpec sequencing](../../roadmap.md) orders dependencies. [Historical controls](../../../benchmarks/README.md) document past runs. [The matrix](../../../benchmarks/MATRIX.md) owns future numerical and measurement rules.

Keep M0–M9 as stable references. Move the deferred tensor portions of M1 and M4 into M11 and isolate training in M10. Splitting the work avoids requiring a batch API before measuring one CPU channel.

## Validation

Check identifiers, dependencies, relative links and historical file counts against the base revision. Validate all OpenSpec changes strictly. Treat any measurement without an exact baseline or a passed parity check as exploratory. Future changes must attach evidence before changing status.
