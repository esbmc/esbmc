fn main() {
    let x = esbmc::any_f32();
    let y = esbmc::any_f32();
    let r = x.powf(y);
    if x >= 0.0 && x.is_sign_positive() && !y.is_nan() {
        assert!(r >= 0.0 && r.is_sign_positive());
        assert!(!(x > 1.0 && y > 0.0) || r >= 1.0);
        assert!(!(x < 1.0 && y > 0.0) || r <= 1.0);
        assert!(y != 0.0 || r == 1.0);
    }
    assert!(!x.is_nan() || r.is_nan() || (y == 0.0 && r == 1.0));
    assert!(1.0f64.powf(f64::INFINITY) == 1.0);
}
