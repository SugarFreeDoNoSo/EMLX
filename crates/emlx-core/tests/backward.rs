use emlx_core::Rotation;

#[test]
fn empty_seed_and_shape() {
    let r = Rotation::new(1., 0.).unwrap().to_f32();
    let g = r.backward(&[], &[], [0.; 2], [2., -3.]).unwrap();
    assert!(g.dx.is_empty());
    assert_eq!(g.dinitial, [2., -3.]);
    assert_eq!((g.dtau, g.domega), (0., 0.));
    assert!(r.backward(&[], &[[0.; 2]], [0.; 2], [0.; 2]).is_none());
}

#[test]
fn single_loss_plus_terminal() {
    let r = Rotation::new(2., 0.).unwrap();
    let h = [1., 2.];
    let g = r
        .backward(&[r.step(h, 9.)], &[[2., 3.]], h, [1., -1.])
        .unwrap();
    let q = (-0.5_f64).exp();
    assert_eq!(g.dx, vec![3.]);
    assert_eq!(g.dinitial, [3. * q, 2. * q]);
    assert!((g.dtau - 7. * q / 4.).abs() < 1e-14);
    assert!((g.domega + 4. * q).abs() < 1e-14);
}
