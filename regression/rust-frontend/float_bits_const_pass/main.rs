fn main() {
    assert!(1.0f32.to_bits() == 0x3F80_0000);
    assert!((-0.0f32).to_bits() == 0x8000_0000);
    assert!(f32::INFINITY.to_bits() == 0x7F80_0000);
    assert!(1.5f64.to_bits() == 0x3FF8_0000_0000_0000);
    assert!(f32::from_bits(0x4049_0FDB) == 3.141_592_7);
    assert!(f64::from_bits(0xBFF0_0000_0000_0000) == -1.0);
}
