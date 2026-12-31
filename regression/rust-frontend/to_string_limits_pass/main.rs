fn main() {
    assert!(i8::MIN.to_string() == "-128" && i8::MAX.to_string() == "127");
    assert!(u8::MAX.to_string() == "255" && 0u8.to_string() == "0");
    assert!(i16::MIN.to_string() == "-32768" && u16::MAX.to_string() == "65535");
    assert!(i32::MIN.to_string() == "-2147483648" && u32::MAX.to_string() == "4294967295");
    assert!(i64::MIN.to_string() == "-9223372036854775808");
    assert!(i64::MAX.to_string() == "9223372036854775807");
    assert!(u64::MAX.to_string() == "18446744073709551615");
    assert!(isize::MIN.to_string() == "-9223372036854775808");
    assert!(usize::MAX.to_string() == "18446744073709551615");
    assert!(0i64.to_string() == "0" && (-10i64).to_string() == "-10");
}
