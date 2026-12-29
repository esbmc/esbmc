fn main() {
    let x = esbmc::any_f32();
    esbmc::assume(x == -5.0);
    // -5.0 % 3.0 is -2.0; IEEE remainder would give 1.0.
    assert!(x % 3.0 == 1.0);
}
