fn main() {
    let x = esbmc::any_u8();
    let n = x.leading_zeros();
    assert!(n <= 8);
    assert!((n == 8) == (x == 0));
    if x != 0 {
        assert!((x >> (7 - n)) == 1);
    }
    assert!(0u32.leading_zeros() == 32);
    assert!(1u64.leading_zeros() == 63);
    assert!(u16::MAX.leading_zeros() == 0);
    assert!((-1i32).leading_zeros() == 0);
    assert!(i64::MAX.leading_zeros() == 1);
}
