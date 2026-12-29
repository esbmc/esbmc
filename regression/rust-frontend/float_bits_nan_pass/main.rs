fn main() {
    // A NaN has an all-ones exponent and a non-zero mantissa, whatever its payload.
    let x = esbmc::any_f32();
    esbmc::assume(x.is_nan());
    assert!(x.to_bits() & 0x7F80_0000 == 0x7F80_0000);
    assert!(x.to_bits() & 0x007F_FFFF != 0);
}
