fn main() {
    let x = esbmc::any_f64();
    let y = esbmc::any_f32();
    let n = esbmc::any_i32();
    esbmc::assume(n & 1 == 0);
    // An even power is never negative, including -0.0 and -infinity.
    let a = x.powi(2);
    assert!(a.is_nan() || a.is_sign_positive());
    let b = y.powi(4);
    assert!(b.is_nan() || b.is_sign_positive());
    let c = x.powi(n);
    assert!(c.is_nan() || c.is_sign_positive());
    assert!(!x.is_nan() || a.is_nan());
    assert!(!y.is_nan() || b.is_nan());
}
