## Why
Run 51381893126 passed installation and both builds on all five Windows interpreters but failed exact wheel comparison. The original run did not retain member-level evidence.

## What Changes
Investigate MSVC linker variability on a dedicated branch from the packaging revision. Add read-only diagnostics, a Windows control experiment and deterministic linking for the verified builds.

## Impact
Keep the 20-cell matrix, both NumPy installations, same-path clean builds, hashes and raw cmp. No publication, branch integration, binary rewriting or exception to the release gate.
