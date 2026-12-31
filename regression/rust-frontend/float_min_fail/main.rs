fn main() {
    let x = esbmc::any_f32();
    let y = esbmc::any_f32();
    esbmc::assume(!x.is_nan());
    // Fails when y < x.
    assert!(x.min(y) == x);
}
