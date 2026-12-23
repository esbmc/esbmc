// esbmc-oracle: enclosure draws
fn main() {
    let x = esbmc::any_f64();
    esbmc::assume(x < -0.5 && x > -100.0);
    // A negative base has no real square root.
    let r = x.powf(0.5);
    assert!(!r.is_nan());
}
