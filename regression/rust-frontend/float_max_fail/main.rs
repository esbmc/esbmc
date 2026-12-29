fn main() {
    let x = esbmc::any_f64();
    let y = esbmc::any_f64();
    esbmc::assume(!y.is_nan());
    // Fails when x > y.
    assert!(x.max(y) == y);
}
