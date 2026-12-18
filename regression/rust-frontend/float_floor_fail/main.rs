fn main() {
    let x = esbmc::any_f64();
    esbmc::assume(x > -1.0 && x < 0.0);
    // floor rounds toward -inf, to -1; trunc would give -0.0 == 0.0.
    assert!(x.floor() == 0.0);
}
