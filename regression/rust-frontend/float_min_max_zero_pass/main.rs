fn main() {
    // Either zero may be returned, but no other value.
    assert!((-0.0f64).min(0.0) == 0.0);
    assert!((-0.0f64).max(0.0) == 0.0);
    // Both operands have the same sign.
    assert!((-0.0f64).min(-0.0).is_sign_negative());
    assert!((-0.0f64).max(-0.0).is_sign_negative());
    assert!(0.0f64.min(0.0).is_sign_positive());
    assert!(0.0f64.max(0.0).is_sign_positive());
}
