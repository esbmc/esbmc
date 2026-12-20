fn main() {
    let x = esbmc::any_f32();
    esbmc::assume(x == 0.0);
    // x may be -0.0, which compares equal to 0.0.
    assert!(x.is_sign_positive());
}
