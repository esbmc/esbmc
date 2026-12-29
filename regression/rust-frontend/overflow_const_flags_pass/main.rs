fn main() {
    assert!(200u8.overflowing_add(100).1);
    assert!(!200u8.overflowing_add(55).1);
    assert!(5u8.overflowing_sub(6).1);
    assert!(!6u8.overflowing_sub(6).1);
    assert!(i8::MIN.overflowing_sub(1).1);
    assert!(!i8::MIN.overflowing_sub(0).1);
    assert!(i8::MAX.overflowing_add(1).1);
    assert!(!i8::MAX.overflowing_add(i8::MIN).1);
    assert!(i8::MIN.overflowing_mul(-1).1);
    assert!(!(-64i8).overflowing_mul(2).1);
    assert!(65536u32.overflowing_mul(65536).1);
    assert!(!65535u32.overflowing_mul(65535).1);
    assert!((1u64 << 32).overflowing_mul(1 << 32).1);
    assert!(!(1u64 << 31).overflowing_mul(1 << 32).1);
    assert!((-1i32).overflowing_sub(i32::MAX).0 == i32::MIN);
}
