fn main() {
    let x = -0.0f64;
    // sin(-0.0) is -0.0.
    assert!(!x.sin().is_sign_negative());
}
