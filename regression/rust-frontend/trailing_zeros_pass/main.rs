fn main() {
    let x = esbmc::any_u8();
    let n = x.trailing_zeros();
    assert!(n <= 8);
    assert!((n == 8) == (x == 0));
    if x != 0 {
        assert!((x >> n) & 1 == 1);
        assert!(x & ((1u8 << n) - 1) == 0);
    }
    let s = esbmc::any_i8();
    assert!(s.trailing_zeros() == (s as u8).trailing_zeros());
    assert!(0u32.trailing_zeros() == 32);
    assert!(1u64.trailing_zeros() == 0);
    assert!(8u16.trailing_zeros() == 3);
    assert!(u16::MAX.trailing_zeros() == 0);
    assert!((-1i32).trailing_zeros() == 0);
    assert!(i32::MIN.trailing_zeros() == 31);
    assert!(i64::MIN.trailing_zeros() == 63);
    assert!(0u128.trailing_zeros() == 128);
    assert!((1u128 << 100).trailing_zeros() == 100);
    assert!(0i8.trailing_zeros() == 8);
    assert!(0x80u8.trailing_zeros() == 7);
}
