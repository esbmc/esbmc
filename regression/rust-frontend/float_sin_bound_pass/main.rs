fn main() {
    let x = esbmc::any_f32();
    let y = esbmc::any_f64();
    let (s, c) = (x.sin(), x.cos());
    assert!(s.is_nan() || (s >= -1.0 && s <= 1.0));
    assert!(c.is_nan() || (c >= -1.0 && c <= 1.0));
    let (s, c) = (y.sin(), y.cos());
    assert!(s.is_nan() || (s >= -1.0 && s <= 1.0));
    assert!(c.is_nan() || (c >= -1.0 && c <= 1.0));
    // A NaN or an infinity has no sine or cosine.
    assert!(x.is_finite() || x.sin().is_nan());
    assert!(y.is_finite() || y.cos().is_nan());
}
