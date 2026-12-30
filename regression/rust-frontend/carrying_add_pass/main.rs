fn main() {
    let (a, b, carry) = (esbmc::any_u64(), esbmc::any_u64(), esbmc::any_bool());
    let (v, out) = a.carrying_add(b, carry);
    assert!(v as u128 + ((out as u128) << 64) == a as u128 + b as u128 + carry as u128);

    assert!(u8::MAX.carrying_add(0, true) == (0, true));
    assert!(u8::MAX.carrying_add(u8::MAX, true) == (u8::MAX, true));
    assert!(u128::MAX.carrying_add(u128::MAX, false) == (u128::MAX - 1, true));
}
