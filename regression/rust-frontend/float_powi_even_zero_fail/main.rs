// esbmc-oracle: enclosure draws
fn main() {
    let x = esbmc::any_f64();
    esbmc::assume(x == 0.0);
    // 0.0 squared is 0.0, not positive.
    assert!(x.powi(2) > 0.0);
}
