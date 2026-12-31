fn main() {
    let y = esbmc::any_f32();
    esbmc::assume(!y.is_nan());
    assert!(y.is_sign_negative() == (y.to_bits() >> 31 == 1));
    esbmc::assume(y.is_normal());
    assert!(y != 0.0 && y.is_finite() && y.abs() >= f32::MIN_POSITIVE);
}
