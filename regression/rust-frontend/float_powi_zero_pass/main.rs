fn main() {
    let x = esbmc::any_f64();
    let y = esbmc::any_f32();
    // Any base, a NaN or an infinity included, to the power 0 is 1.
    assert!(x.powi(0) == 1.0);
    assert!(y.powi(0) == 1.0);
    assert!(f64::NAN.powi(0) == 1.0);
}
