// esbmc-oracle: enclosure draws
fn main() {
    let x = esbmc::any_f64();
    // Subnormal: its exponent bits are zero, its logarithm is below -1026.
    esbmc::assume(x > 0.0 && x < 1.0e-309);
    assert!(x.log2() >= -1023.5);
}
