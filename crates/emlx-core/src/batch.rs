use super::{Add, Mul, Rotation, Sub};

/// Contiguous stream-major gradients and sums for shared parameters.
pub struct BatchGrad<T> {
    pub dx: Vec<T>,
    pub dinitial: Vec<[T; 2]>,
    pub dtau: f64,
    pub domega: f64,
}

fn width(samples: usize, streams: usize) -> Option<usize> {
    let n = samples.checked_div(streams)?;
    (n * streams == samples).then_some(n)
}

impl<T> Rotation<T>
where
    T: Copy + Into<f64> + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    /// Each initial state selects one consecutive, equally long input stream.
    pub fn trace_batch(self, x: &[T], initial: &[[T; 2]]) -> Option<Vec<[T; 2]>> {
        let n = width(x.len(), initial.len())?;
        let mut out = Vec::with_capacity(x.len());
        for (i, &start) in initial.iter().enumerate() {
            let mut state = start;
            for &v in &x[i * n..(i + 1) * n] {
                state = self.step(state, v);
                out.push(state);
            }
        }
        Some(out)
    }
    /// Stream order determines the f64 parameter reduction order.
    pub fn backward_batch(
        self,
        h: &[[T; 2]],
        grad: &[[T; 2]],
        initial: &[[T; 2]],
        terminal: &[[T; 2]],
    ) -> Option<BatchGrad<T>> {
        let n = width(h.len(), initial.len())?;
        if h.len() != grad.len() || initial.len() != terminal.len() {
            return None;
        }
        let mut out = BatchGrad {
            dx: Vec::with_capacity(h.len()),
            dinitial: Vec::with_capacity(initial.len()),
            dtau: 0.,
            domega: 0.,
        };
        for (i, (&start, &end)) in initial.iter().zip(terminal).enumerate() {
            let range = i * n..(i + 1) * n;
            let g = self.backward(&h[range.clone()], &grad[range], start, end)?;
            out.dx.extend(g.dx);
            out.dinitial.push(g.dinitial);
            out.dtau += g.dtau;
            out.domega += g.domega;
        }
        Some(out)
    }
}

#[test]
fn ragged_and_empty() {
    let r = Rotation::new(3., 0.1).unwrap();
    let seeds = [[1., 2.], [3., 4.]];
    assert!(r.trace_batch(&[], &[]).is_none());
    assert!(r.trace_batch(&[1.], &seeds).is_none());
    assert!(r.backward_batch(&[], &[], &seeds, &[]).is_none());
    assert!(r.backward_batch(&seeds, &[], &seeds, &seeds).is_none());
    let g = r.backward_batch(&[], &[], &seeds, &seeds).unwrap();
    assert_eq!(g.dinitial, seeds);
    assert!(g.dx.is_empty());
    assert_eq!((g.dtau, g.domega), (0., 0.));
    assert_eq!(
        r.trace_batch(&[1., -1.], &seeds).unwrap(),
        [r.step(seeds[0], 1.), r.step(seeds[1], -1.)]
    );
}
