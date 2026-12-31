fn main() {
    assert!(0x1234u16.swap_bytes() == 0x3412);
    assert!(0x12345678u32.swap_bytes() == 0x78563412);
    assert!(1u8.reverse_bits() == 0x80);
    assert!(0x0Fu8.reverse_bits() == 0xF0);
    assert!(0x01u16.reverse_bits() == 0x8000);
    assert!(0x81u8.rotate_left(1) == 0x03);
    assert!(0x81u8.rotate_left(9) == 0x03);
    assert!(0x81u8.rotate_left(0) == 0x81);
    assert!(0x81u8.rotate_left(8) == 0x81);
    assert!(0x81u8.rotate_right(1) == 0xC0);
    assert!((-1i8).count_ones() == 8);
    assert!(i64::MIN.count_ones() == 1);
    assert!(i8::MIN.rotate_left(1) == 1);
    assert!((-2i16).reverse_bits() == 0x7FFF);
    assert!(0u32.count_ones() == 0);
    assert!(u128::MAX.count_ones() == 128);
    assert!(1u128.swap_bytes() == 1u128 << 120);
    assert!(1u128.reverse_bits() == 1u128 << 127);
    assert!((1u128 << 127).rotate_left(1) == 1);
    assert!(!0xFFu8.is_power_of_two());
    assert!(64u8.is_power_of_two());
    assert!(65u8.next_power_of_two() == 128);
}
