const BIG: u128 = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;

fn main() {
    assert!(BIG >> 64 == 0x0123_4567_89ab_cdef);
    assert!(BIG as u64 == 0xfedc_ba98_7654_3210);
    assert!(BIG > u64::MAX as u128);
    assert!(u128::MAX.wrapping_add(1) == 0);
    assert!(u128::MAX.leading_zeros() == 0);
    assert!(1u128.leading_zeros() == 127);
    assert!((-1i128) as u128 == u128::MAX);
    assert!(i128::MIN < 0 && i128::MAX > 0);
    assert!(i128::MIN as u128 == 1u128 << 127);
}
