fn main() {
    let x = f32::INFINITY;
    // The sine of an infinity is NaN.
    assert!(!x.sin().is_nan());
}
