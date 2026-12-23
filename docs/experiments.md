# CPU reference results

[Hoja de ruta](../ROADMAP.md)

The tables below use the Python scripts under [reference](../reference). The reference system ran Linux x86-64, Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0 with one OpenBLAS thread. Rerun the [commands in the README](../README.md) to check a new implementation.

## Phase after a full cycle

We start from the complex state 1. The transition has modulus exp(−1/P) and angle 2π/P, where P is the number of steps per cycle. In exact arithmetic the state after P steps is exp(−1), approximately 0.36787944. The test implements a two-component rotation and a real second-order recurrence using FP32. The outputs below represent the real part.

| P | Second order | Rotation |
|---:|---:|---:|
| 128 | 0.36787507 | 0.36787945 |
| 1,024 | 0.36786726 | 0.36786824 |
| 4,096 | 0.36747888 | 0.36790100 |
| 8,192 | 0.36564586 | 0.36784485 |
| 16,000 | 0.34465927 | 0.36782178 |
| 32,000 | 0.05227667 | 0.36759833 |

The second-order coefficients encode phase via a cosine close to one. A follow-up experiment should separate rounding of the coefficients from rounding at each step.

## Forward and backward passes

We compared a 125-block scan with a sequential FP64 baseline using 32,000 steps, 128 channels and 256 steps per block. Each channel keeps its coefficients fixed. The relative error is the L2 norm of the difference divided by the L2 norm of the baseline. Parameter reductions use FP64.

| Dtype | Output | Input gradient | Parameter gradient |
|---|---:|---:|---:|
| FP64 | 4.390e-15 | 4.544e-15 | 1.011e-14 |
| FP32 | 5.479e-6 | 5.737e-6 | 1.316e-5 |

The tests include finite differences, an impulse at a block boundary and partial final blocks.

## Learning an impulse response

Each model uses four real parameters, 16 starts per fit and 10 noise seeds. The input is an impulse. Fits use 64 observations with additive Gaussian noise (standard deviation 0.01). The scores are median RMSE on the next 192 clean values. Lower is better.

| Signal | Independent real modes | Damped rotation | Second order |
|---|---:|---:|---:|
| Damped oscillation | 0.2433032 | 0.0036373 | 0.0036373 |
| Sum of decays | 0.0036490 | 0.0686081 | 0.0036490 |

These targets deliberately isolate two kinds of dynamics. The results do not establish speed, sample efficiency on natural data or a language model advantage.
