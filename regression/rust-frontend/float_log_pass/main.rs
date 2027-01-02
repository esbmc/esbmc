fn main() {
    let x = esbmc::any_f32();
    let r = x.log2();
    assert!((x.is_nan() || x < 0.0) == r.is_nan());
    if x > 0.0 {
        assert!(if x >= 1.0 { r >= 0.0 } else { r <= 0.0 });
        assert!(r > -149.1 && (r < 128.1 || x == f32::INFINITY));
    }
    assert!(1.0f64.ln() == 0.0 && 1.0f32.log10() == 0.0);
    assert!((-0.0f32).ln() == f32::NEG_INFINITY && f64::INFINITY.log10() == f64::INFINITY);
    assert!((std::f64::consts::E.ln() - 1.0).abs() < 3e-2);
    assert!((1000.0f64.log10() - 3.0).abs() < 3e-2);
    let r = 0.375f32.log2();
    assert!(r > -1.46 && r < -1.38);
    let r = f32::MAX.ln();
    assert!(r > 88.7 && r < 88.8);
}
