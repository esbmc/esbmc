fn main() {
    let x = esbmc::any_f64();
    // A NaN is ignored, so the result is in the range for every x.
    let bounded = x.max(-1.0).min(1.0);
    assert!((-1.0..=1.0).contains(&bounded));
    if x.abs() < 1.0 {
        assert!(bounded == x);
    }
}
