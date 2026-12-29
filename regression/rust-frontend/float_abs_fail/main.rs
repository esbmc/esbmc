fn main() {
    let x = esbmc::any_f32();
    esbmc::assume(!x.is_nan());
    // Fails for every negative x.
    assert!(x.abs() == x);
}
