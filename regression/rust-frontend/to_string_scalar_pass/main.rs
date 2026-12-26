fn main() {
    assert!(17u8.to_string() == "17");
    assert!((-300i32).to_string() == "-300");
    assert!(i64::MIN.to_string() == "-9223372036854775808");
    assert!(u64::MAX.to_string() == "18446744073709551615");
    assert!(0i8.to_string() == "0");
    assert!(true.to_string() == "true");
    assert!('é'.to_string() == "é");
}
