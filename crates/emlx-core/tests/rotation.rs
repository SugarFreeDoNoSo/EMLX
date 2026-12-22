use emlx_core::Rotation;
use std::f64::consts::{FRAC_PI_2, TAU};

#[test]
fn input_is_added_after_rotation() {
    let rotation = Rotation::new(1.0, FRAC_PI_2).unwrap();
    let initial = rotation.step([0.0, 0.0], 1.0);
    assert_eq!(initial, [1.0, 0.0]);
    let [x, y] = rotation.step(initial, 2.0);
    assert!((x - 2.0).abs() < 1e-14);
    assert!((y - (-1.0_f64).exp()).abs() < 1e-14);
}

#[test]
fn invalid_parameters_are_rejected() {
    for tau in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(Rotation::new(tau, 0.0).is_none());
    }
    for omega in [f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
        assert!(Rotation::new(1.0, omega).is_none());
    }
}

#[test]
fn one_cycle_matches_numpy_and_the_closed_form() {
    // Real FP32 output from reference/emlx_scan.py, long_period(period).
    let cases: [(u32, f64); 6] = [
        (128, 0.36787945),
        (1_024, 0.36786824),
        (4_096, 0.36790100),
        (8_192, 0.36784485),
        (16_000, 0.36782178),
        (32_000, 0.36759833),
    ];
    let exact = (-1.0_f64).exp();
    for (period, expected) in cases {
        let tau = f64::from(period);
        let rotation = Rotation::new(tau, TAU / tau).unwrap();
        let single = rotation.to_f32();
        let mut s64 = [1.0, 0.0];
        let mut s32 = [1.0, 0.0];
        for _ in 0..period {
            s64 = rotation.step(s64, 0.0);
            s32 = single.step(s32, 0.0);
        }
        let error = (s64[0] - exact).hypot(s64[1]);
        assert!(error < 1e-11, "FP64 period {period}, error {error}");
        let real = f64::from(s32[0]);
        let imag = f64::from(s32[1]);
        assert!(
            (real - expected).abs() < 2e-6,
            "FP32 period {period}, {real}"
        );
        assert!((real - exact).hypot(imag) < 3e-4, "FP32 period {period}");
    }
}
