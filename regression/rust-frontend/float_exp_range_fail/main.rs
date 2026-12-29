// esbmc-oracle: enclosure draws
fn main() {
    let x = esbmc::any_f64();
    esbmc::assume(x >= 1.0 && x <= 2.0);
    // e^x is at least e.
    assert!(x.exp() < 2.7);
}
