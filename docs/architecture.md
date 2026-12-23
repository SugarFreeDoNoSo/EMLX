# Architecture decision 001 · Two real components for one memory channel

[Project roadmap](../ROADMAP.md)

The CPU reference uses a damped rotation with fixed coefficients. A state has two real components, x and y. For each input u, calculate both outputs from the old state.

```text
r = exp(-1/tau)
a = r * cos(omega)
b = r * sin(omega)
x_next = a*x - b*y + u
y_next = b*x + a*y
```

The Rust caller owns the state and may feed the next sequence chunk without allocating additional memory. Coefficients are computed in FP64 and rounded once for FP32 execution. The application should validate its range of time constants. Very small damping may round the modulus to one.

A scalar second-order recurrence represents the same homogeneous solution in exact arithmetic. The [long-period test](experiments.md) shows why we keep both formulations in the numerical suite. The Rust implementation currently focuses on the rotation.

## Next decision

A block acts on an incoming state by an affine transform. For consecutive blocks with transforms (A, u) then (B, v), the combined transform is (BA, Bu + v). Composition is associative in exact arithmetic. A parallel implementation must preserve time order and test floating-point drift. The recurrence and the Exp-Minus-Log operator have different algebraic properties. The scan uses associativity of composition only.
