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
        })
    }

    /// Round once, after computing both coefficients in double precision.
    pub fn to_f32(self) -> Rotation<f32> {
        Rotation {
            real: self.real as f32,
            imag: self.imag as f32,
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
