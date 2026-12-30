# EMLX

Distribution **eml-recurrence**, import `eml_recurrence`. Local experimental wheels only. See the [Python example](PACKAGE.md).

[Python CPU · 0.1.1.dev6](docs/python.md) · [rotate_backward](docs/backward.md) · [OpenSpec](openspec/roadmap.md) · [Batch](docs/batch.md) · [Release](docs/release.md) · [SGD](benchmarks/training/README.md)

[Español](README.es.md) · [Roadmap](ROADMAP.md) · [Design](docs/architecture.md) · [Contributing](CONTRIBUTING.md) · [Support](SUPPORT.md)

EMLX is a research project on recurrent memory for long sequences. The initial Rust crate implements a damped rotation with two real state components. Two Python experiments provide numerical references for a future GPU implementation.

## A first question

How well does an FP32 state preserve a slow oscillation for 32,000 steps? For a period and decay time of 32,000, the expected real output after one cycle is 0.367879. In one CPU run a two-component rotation reached 0.367598 and a mathematically equivalent second-order recurrence reached 0.052277.

[See the test conditions and numerical results](docs/experiments.md). These experiments use synthetic signals. GPU throughput and language modeling quality remain open questions.

## Run the Rust tests

The crate uses the Rust standard library. Run from the repository root with a recent stable Rust toolchain.

```sh
cargo test -p emlx-core --locked
```

The state is a pair of real numbers. This example injects a single impulse and propagates it for one cycle.

```rust
use emlx_core::Rotation;
use std::f64::consts::TAU;

let channel = Rotation::new(32_000.0, TAU / 32_000.0).unwrap().to_f32();
let mut state = channel.step([0.0, 0.0], 1.0);
for _ in 0..32_000 {
    state = channel.step(state, 0.0);
}
println!("{state:?}");
```

## Reproduce the CPU experiments

Use a Python 3.12 virtual environment and run these commands from the repository root.

```sh
python -m pip install -r reference/requirements.txt
python -m unittest discover -s tests -v
python reference/emlx_scan.py
python reference/emlx_memoria.py
```

The first script checks the forward and backward passes of a block scan. The second fits three four-parameter models on noisy observations and evaluates extrapolation against clean targets. The scripts print their reports in Spanish.

## License

[Apache License 2.0](LICENSE)
