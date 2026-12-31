fn main() {
    let x = esbmc::any_f32();
    esbmc::assume(x.is_nan());
    // max ignores a NaN operand instead of propagating it.
    assert!(x.max(0.0).is_nan());
}
