fn main() {
    let x = esbmc::any_f64();
    let n = esbmc::any_i32();
    esbmc::assume(n & 1 == 1);
    // An odd power keeps the sign of the base, -0.0 included.
    let r = x.powi(n);
    assert!(r.is_nan() == x.is_nan());
    assert!(x.is_nan() || r.is_sign_negative() == x.is_sign_negative());
    assert!(x.powi(3).is_sign_negative() == x.is_sign_negative() || x.is_nan());
}
