fn main() {
    // sin keeps the sign of a zero argument, as every libm does.
    let (a, b) = (0.0f32, -0.0f32);
    assert!(a.sin() == 0.0 && !a.sin().is_sign_negative());
    assert!(b.sin() == 0.0 && b.sin().is_sign_negative());
    let (c, d) = (0.0f64, -0.0f64);
    assert!(c.sin() == 0.0 && !c.sin().is_sign_negative());
    assert!(d.sin() == 0.0 && d.sin().is_sign_negative());
    let z = esbmc::any_f64();
    esbmc::assume(z == 0.0);
    assert!(z.sin() == 0.0);
}
