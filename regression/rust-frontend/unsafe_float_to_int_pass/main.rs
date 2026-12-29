fn main() {
    // Concrete values, truncating toward zero, at both ends of each range.
    assert!(unsafe { 127.9f32.to_int_unchecked::<i8>() } == 127);
    assert!(unsafe { (-128.9f32).to_int_unchecked::<i8>() } == -128);
    assert!(unsafe { 255.9f64.to_int_unchecked::<u8>() } == 255);
    assert!(unsafe { (-0.9f32).to_int_unchecked::<u8>() } == 0);
    assert!(unsafe { (-2147483648.0f32).to_int_unchecked::<i32>() } == i32::MIN);
    assert!(unsafe { (-9223372036854775808.0f64).to_int_unchecked::<i64>() } == i64::MIN);
    assert!(unsafe { 18446744073709549568.0f64.to_int_unchecked::<u64>() } == 18446744073709549568);
    assert!(unsafe { 2147483520.0f32.to_int_unchecked::<i32>() } == 2147483520);
}
