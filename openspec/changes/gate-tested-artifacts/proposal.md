## Why
M10 and M11 ship as native wheels. Rebuilding after verification loses the identity of the tested bytes.

## What Changes
Use one canonical source archive across the frozen matrix. Keep the first tested wheel in each cell. Require a complete manifest and verify TestPyPI evidence offline before any future promotion.

## Impact
Release preparation only. Depends on Windows reproducibility controls and add-cpu-sgd/matrix.json. No runtime, publisher or permission change.
