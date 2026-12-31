// esbmc-oracle: enclosure draws
fn main() {
    let x = esbmc::any_f64();
    let y = esbmc::any_f64();
    esbmc::assume(x > 1.0 && y <= 0.0);
    // A power of a base above 1 is at most 1 unless the exponent is positive.
    assert!(x.powf(y) > 1.0);
}
