fn main() {
    // cos of either zero is exactly 1.
    assert!(0.0f32.cos() == 1.0 && (-0.0f32).cos() == 1.0);
    assert!(0.0f64.cos() == 1.0 && (-0.0f64).cos() == 1.0);
    let z = esbmc::any_f32();
    esbmc::assume(z == 0.0);
    assert!(z.cos() == 1.0);
}
