fn main() {
    let x = esbmc::any_f32();
    // sin has no exactly specified result.
    assert!(x.sin() <= 1.0 || x.is_nan());
}
