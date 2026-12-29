fn main() {
    let x = esbmc::any_f32();
    let r = x.exp();
    assert!(x.is_nan() == r.is_nan());
    if !x.is_nan() {
        assert!(r >= 0.0 && r.is_sign_positive());
        assert!(if x >= 0.0 { r >= 1.0 } else { r <= 1.0 });
    }
    assert!(0.0f32.exp() == 1.0 && (-0.0f64).exp2() == 1.0);
    assert!(f64::INFINITY.exp() == f64::INFINITY && f32::NEG_INFINITY.exp2() == 0.0);
    // Far below the range of exponents.
    let y = esbmc::any_f64();
    if y < -1100.0 {
        assert!(y.exp() < 1.0e-300 && y.exp2() < 1.0e-300);
    }
    // Results at the ends of the normal range and in the middle of a binade.
    assert!((1.0f64.exp() - std::f64::consts::E).abs() < 6e-2);
    let r = (-1.5f64).exp2();
    assert!(r > 0.34 && r < 0.36);
    let r = 1023.0f64.exp2();
    assert!(r > 8.9e307 && r < 9.0e307);
    let r = (-126.0f32).exp2();
    assert!(r > 1.17e-38 && r < 1.18e-38);
    assert!((-1074.0f64).exp2() < 1.0e-307);
}
