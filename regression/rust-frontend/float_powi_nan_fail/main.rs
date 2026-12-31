fn main() {
    let x = f32::NAN;
    // A NaN to a nonzero power is NaN.
    assert!(!x.powi(3).is_nan());
}
