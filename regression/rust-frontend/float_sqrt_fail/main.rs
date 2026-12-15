fn main() {
    let x = esbmc::any_f32();
    esbmc::assume(x > 1.0 && x < 2.0);
    // sqrt(1 + 2^-23) lies below 1 + 2^-24, so it rounds to 1.0.
    assert!(x.sqrt() > 1.0);
}
