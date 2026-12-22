# Public research roadmap

## Current work

A milestone closes when its evidence is reproducible. A negative finding is useful when the experiment is sound. The detailed acceptance criteria below allow contributors to pick up work even before the online project board exists.

| Milestone | Area | Acceptance evidence |
|---|---|---|
| M0 | Reproduction | Repeat the [CPU results](docs/experiments.md) on a second system, including the cases at 255, 256 and 257 steps. Record versions and errors. |
| M1 | Rust core | Verify coupled FP32 rotation and FP64 baseline for 128 through 32,000 steps in debug and release. Add a batched tensor API with documented shape and stride rules. |
| M2 | Complex numbers and symbolic expressions | Define Exp-Minus-Log terms with variables, a branch convention for the logarithm and domain checks. Verify the expression graph against a direct evaluator. |
| M3 | Differentiation | Check the Rust forward and reverse scans against the Python baseline and finite differences. Include zeros, impulses and partial final blocks. |
| M4 | Python | Expose the tensor and memory operators to Python. Report the supported subset of array operations, dtype conversions and views. |
| M5 | GPU | Implement one device backend. Publish errors, latency and memory for forward and backward passes. |
| M6 | Language | Train a small next-token predictor and report validation loss under a fixed data and parameter budget. |
| M7 | Performance | Compare the model and its memory kernel against documented PyTorch baselines on the same hardware. |
| M8 | Native interface | Provide a versioned C interface and verify identical model outputs from a second language. |
| M9 | Distributed execution | Compare one and multiple workers. Document communication, latency, cost and numerical differences. |

## Starter tasks

- [x] Check partial tails and gradients with the CPU [test suite](tests/test_scan.py).
- [x] Add a two-component [Rust implementation](crates/emlx-core/src/lib.rs) and [rotation tests](crates/emlx-core/tests/rotation.rs).
- [ ] Reproduce both CPU experiments on a second platform and add the environment and errors to the report.
- [ ] Quantify the contribution of coefficient rounding by testing mixed FP32 and FP64 modes separately.
- [ ] Define a minimal batched tensor contract for independent memory channels.
- [ ] Add a Rust reverse pass and cross-check the gradients against fixed fixtures.

## GPU experiment protocol

Start with a batch of one, 128 pairs and 32,000 steps. Report device, driver, compiler, commit, random seed and numerical tolerance. Use identical inputs and verify results before timing. Synchronize the device around timing. Report warm-up separately, then median and p95 over repeated runs. Separate forward, backward and single-token decoding. Specify whether timing includes transfers and compilation. Upload machine-readable results with reproduction instructions.

## Repository plan

Keep numerical references in `reference/`, Rust packages in `crates/`, language adapters in `bindings/` and measurement harnesses in `benchmarks/`. Add each directory with its first implementation. Record significant technical decisions in the repository with their alternatives and testable consequences.
