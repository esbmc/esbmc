fn main() {
    let overlong = [0xC0u8, 0x80];
    assert!(std::str::from_utf8(&overlong).is_ok());
}
