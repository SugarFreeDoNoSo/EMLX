## Decisions
The five failing jobs ran Windows Server 2022 build 20348, image 20261213.394.1, rustc 1.89.0 x86_64-pc-windows-msvc and Maturin 1.17.0 with SOURCE_DATE_EPOCH=1798040704. Each first differing archive byte was 2057 (one-based). This does not identify a PE field.

Run two additional untreated builds for CPython 3.10 from the identical sdist and path. Record both hashes, member deltas, COFF timestamp, debug and export information. Compare with two fresh builds using MSVC /Brepro. Only the extra control is observational. The mandatory builds on every platform must match without normalization. Keep the primary comparison even if diagnostics fail. Attribute only the deltas observed in this experiment. A fixed-path match does not establish reproducibility across machines or paths.
