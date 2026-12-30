fn main() {
    let (a, b, borrow) = (esbmc::any_u32(), esbmc::any_u32(), esbmc::any_bool());
    let (v, out) = a.borrowing_sub(b, borrow);
    assert!(v as i64 - ((out as i64) << 32) == a as i64 - b as i64 - borrow as i64);

    assert!(0u8.borrowing_sub(0, true) == (u8::MAX, true));
    assert!(0u8.borrowing_sub(u8::MAX, true) == (0, true));
    assert!(0u128.borrowing_sub(u128::MAX, false) == (1, true));
}
