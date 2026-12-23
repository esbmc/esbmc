// esbmc-oracle: enclosure draws
fn main() {
    let x = esbmc::any_f64();
    esbmc::assume(x >= 8.0 && x <= 16.0);
    // log2 of 8 is 3.
    assert!(x.log2() < 3.0);
}
