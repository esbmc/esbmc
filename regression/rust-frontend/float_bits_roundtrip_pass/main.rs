fn main() {
    // Any non-NaN float survives a round trip, including both zeros.
    let b = esbmc::any_u32();
    let f = f32::from_bits(b);
    esbmc::assume(!f.is_nan());
    assert!(f.to_bits() == b);

    let d = esbmc::any_f64();
    esbmc::assume(!d.is_nan());
    assert!(f64::from_bits(d.to_bits()).to_bits() == d.to_bits());
}
