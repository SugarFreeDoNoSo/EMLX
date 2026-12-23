# Contributing

[Project roadmap](ROADMAP.md)

Contributions in English or Spanish are welcome. To start, run either [reference experiment](README.md) and report how the result changes on your machine. A GPU is optional.

1. For a new backend or a public API change, open an issue describing the use case and proposed test. For a small fix, open a pull request directly.
2. Include a minimal reproduction and a test for any numerical change. If an operation changes precision, report both absolute and relative errors.
3. For performance claims, follow the [measurement protocol](benchmarks/MATRIX.md). Include failures and the baseline.
4. Remove credentials and private data from logs. Keep large weights and datasets outside Git. Document their provenance and license if required for reproduction.

## Working together

Critique ideas with evidence, respect contributors and disclose conflicts of interest. Avoid harassment and personal attacks. Report abuse privately to the maintainers. For sensitive security issues, use GitHub's private vulnerability reporting feature when available and avoid publishing sensitive details in issues.
