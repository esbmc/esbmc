fn main() {
    let x = esbmc::any_f32();
    let y = esbmc::any_f32();
    if !x.is_nan() {
        assert!(x.abs() >= 0.0 && (-x).abs() == x.abs());
        assert!(x.copysign(y).abs() == x.abs());
    }
    if x.is_finite() {
        assert!(x - x == 0.0);
    }
    if y != 0.0 && !y.is_nan() {
        assert!(x.is_nan() || x.copysign(y).signum() == y.signum());
    }
    let d = esbmc::any_f64();
    assert!(d.abs() >= 0.0 || d.is_nan());
}
