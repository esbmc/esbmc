fn main() {
    let s = String::from_utf16(&[0x41, 0xd834, 0x41]);
    assert!(s.is_err());
}
