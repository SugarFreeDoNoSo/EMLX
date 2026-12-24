//! A recurrent memory channel with two real state components.
//!
//! Its complex form is `z[t] = exp(-1/tau + i*omega) * z[t-1] + input[t]`.
//! The input is real. The caller keeps the state between steps.
//!
//! ```
//! use emlx_core::Rotation;
//! use std::f64::consts::TAU;
//!
//! let rotation = Rotation::new(32_000.0, TAU / 32_000.0).unwrap().to_f32();
//! let mut state = [0.0, 0.0];
//! for input in [1.0, 0.0, 0.0] {
//!     state = rotation.step(state, input);
//! }
//! assert!(state[1] > 0.0);
//! ```

#![forbid(unsafe_code)]

use std::ops::{Add, Mul, Sub};

/// Precomputed real and imaginary components of a damped rotation.
#[derive(Clone, Copy, Debug)]
pub struct Rotation<T> {
    real: T,
    imag: T,
    tau: f64,
}

impl Rotation<f64> {
    /// `tau` is the decay time in steps and `omega` is the angle in radians per step.
    /// Returns `None` for nonfinite parameters or a nonpositive decay time.
    pub fn new(tau: f64, omega: f64) -> Option<Self> {
        if !tau.is_finite() || tau <= 0.0 || !omega.is_finite() {
            return None;
        }
        let radius = (-1.0 / tau).exp();
        let (sin, cos) = omega.sin_cos();
        Some(Self {
            real: radius * cos,
            imag: radius * sin,
            tau,
        })
    }

    /// Round once, after computing both coefficients in double precision.
    pub fn to_f32(self) -> Rotation<f32> {
        Rotation {
            real: self.real as f32,
            imag: self.imag as f32,
            tau: self.tau,
        }
    }
}

impl<T> Rotation<T>
where
    T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    /// Rotate the previous state, then inject a real input into its first component.
    pub fn step(self, [x, y]: [T; 2], input: T) -> [T; 2] {
        [
            self.real * x - self.imag * y + input,
            self.imag * x + self.real * y,
        ]
    }
}

/// Vector-Jacobian product for a single channel. Parameter reductions use f64.
#[derive(Debug, PartialEq)]
pub struct RotationGrad<T> {
    pub dx: Vec<T>,
    pub dinitial: [T; 2],
    pub dtau: f64,
    pub domega: f64,
}

impl<T> Rotation<T>
where
    T: Copy + Into<f64> + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    /// Differentiate a saved trace of post-step states with one local cotangent
    /// per row. Pass a downstream block's dinitial as terminal, excluding the
    /// local loss. Empty blocks propagate terminal. Unequal row counts return None.
    pub fn backward(
        self,
        states: &[[T; 2]],
        grad: &[[T; 2]],
        initial: [T; 2],
        terminal: [T; 2],
    ) -> Option<RotationGrad<T>> {
        if states.len() != grad.len() {
            return None;
        }
        let mut carry = terminal;
        let mut dx = Vec::with_capacity(grad.len());
        let (mut da, mut db) = (0.0, 0.0);
        let previous = std::iter::once(&initial).chain(&states[..states.len().saturating_sub(1)]);
        for (&[x, y], &[gx, gy]) in previous.rev().zip(grad.iter().rev()) {
            let [u, v] = [gx + carry[0], gy + carry[1]];
            dx.push(u);
            da += u.into() * x.into() + v.into() * y.into();
            db += v.into() * x.into() - u.into() * y.into();
            // Transpose of the simultaneous rotation.
            carry = [self.real * u + self.imag * v, self.real * v - self.imag * u];
        }
        dx.reverse();
        let (a, b) = (self.real.into(), self.imag.into());
        Some(RotationGrad {
            dx,
            dinitial: carry,
            dtau: (da * a + db * b) / self.tau / self.tau,
            domega: db * a - da * b,
        })
    }
}
mod batch;
pub use batch::BatchGrad;

/// Add corresponding elements, rejecting unequal lengths before allocation.
pub fn add<T: Copy + Add<Output = T>>(x: &[T], y: &[T]) -> Option<Vec<T>> {
    (x.len() == y.len()).then(|| x.iter().zip(y).map(|(&a, &b)| a + b).collect())
}

#[test]
fn addition_checks_lengths() {
    assert_eq!(add(&[1.0_f32], &[2.0]), Some(vec![3.0]));
    assert_eq!(add::<f64>(&[], &[]), Some(vec![]));
    assert_eq!(add(&[1.0_f64], &[2.0, 3.0]), None);
}
