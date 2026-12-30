//! NumPy boundary for a single real input stream.
#![forbid(unsafe_code)]

use emlx_core::Rotation;
use numpy::{ndarray::Array2, Element, IntoPyArray, PyArray2, PyReadonlyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::ops::{Add, Mul, Sub};

fn trace<'py, T>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, T>,
    rotation: Rotation<T>,
    mut state: [T; 2],
) -> PyResult<Bound<'py, PyArray2<T>>>
where
    T: Element + Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    let input = x.as_slice()?;
    let mut data = Vec::with_capacity(input.len() * 2);
    for &value in input {
        state = rotation.step(state, value);
        data.extend_from_slice(&state);
    }
    let out = Array2::from_shape_vec((input.len(), 2), data)
        .map_err(|_| PyValueError::new_err("invalid output shape"))?;
    Ok(out.into_pyarray(py))
}

fn coefficients(tau: f64, omega: f64) -> PyResult<Rotation<f64>> {
    Rotation::new(tau, omega)
        .ok_or_else(|| PyValueError::new_err("expected finite tau > 0 and finite omega"))
}

#[pyfunction]
fn rotate32<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f32>,
    tau: f64,
    omega: f64,
    initial: [f32; 2],
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    trace(py, x, coefficients(tau, omega)?.to_f32(), initial)
}

#[pyfunction]
fn rotate64<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    tau: f64,
    omega: f64,
    initial: [f64; 2],
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    trace(py, x, coefficients(tau, omega)?, initial)
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(backward32, module)?)?;
    module.add_function(wrap_pyfunction!(backward64, module)?)?;
    module.add_function(wrap_pyfunction!(rotate32, module)?)?;
    module.add_function(wrap_pyfunction!(rotate64, module)?)
}

use numpy::{PyArray1, PyReadonlyArray2, PyUntypedArrayMethods};

type Grad<'py, T> = (Bound<'py, PyArray1<T>>, Bound<'py, PyArray1<T>>, f64, f64);

fn rows<'a, T: Element>(array: &'a PyReadonlyArray2<'_, T>) -> PyResult<&'a [[T; 2]]> {
    if array.shape()[1] != 2 || !array.is_c_contiguous() {
        return Err(PyValueError::new_err("expected C-contiguous (N, 2) array"));
    }
    Ok(array.as_slice()?.as_chunks::<2>().0)
}

fn reverse<'py, T>(
    py: Python<'py>,
    states: PyReadonlyArray2<'py, T>,
    grad: PyReadonlyArray2<'py, T>,
    rotation: Rotation<T>,
    initial: [T; 2],
    terminal: [T; 2],
) -> PyResult<Grad<'py, T>>
where
    T: Element + Copy + Into<f64> + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    let g = rotation
        .backward(rows(&states)?, rows(&grad)?, initial, terminal)
        .ok_or_else(|| PyValueError::new_err("states and grad must have equal length"))?;
    Ok((
        g.dx.into_pyarray(py),
        g.dinitial.to_vec().into_pyarray(py),
        g.dtau,
        g.domega,
    ))
}

#[pyfunction]
fn backward32<'py>(
    py: Python<'py>,
    states: PyReadonlyArray2<'py, f32>,
    grad: PyReadonlyArray2<'py, f32>,
    tau: f64,
    omega: f64,
    initial: [f32; 2],
    terminal: [f32; 2],
) -> PyResult<Grad<'py, f32>> {
    reverse(
        py,
        states,
        grad,
        coefficients(tau, omega)?.to_f32(),
        initial,
        terminal,
    )
}

#[pyfunction]
fn backward64<'py>(
    py: Python<'py>,
    states: PyReadonlyArray2<'py, f64>,
    grad: PyReadonlyArray2<'py, f64>,
    tau: f64,
    omega: f64,
    initial: [f64; 2],
    terminal: [f64; 2],
) -> PyResult<Grad<'py, f64>> {
    reverse(
        py,
        states,
        grad,
        coefficients(tau, omega)?,
        initial,
        terminal,
    )
}
