fn main() {
    let x = esbmc::any_f32();
    let y = esbmc::any_f32();
    esbmc::assume(!x.is_nan() && !y.is_nan());
    // Fails whenever y is negative or -0.0.
    assert!(x.copysign(y) >= 0.0);
}
