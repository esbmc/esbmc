// esbmc-oracle: enclosure draws
fn main() {
    let n = esbmc::any_i32();
    esbmc::assume(n & 1 == 1);
    // A negative base to an odd power is negative, never positive.
    let r = (-2.0f64).powi(n);
    assert!(r > 0.0);
}
