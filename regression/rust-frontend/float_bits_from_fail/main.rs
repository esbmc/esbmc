fn main() {
    let b = esbmc::any_u32();
    // 0x7F80_0001 is a NaN.
    assert!(!f32::from_bits(b).is_nan());
}
