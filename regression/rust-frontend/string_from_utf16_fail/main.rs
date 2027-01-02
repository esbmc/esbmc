fn main() {
    let s = String::from_utf16(&[0x41, 0xd834, 0xdd1e]).unwrap_or_default();
    let b = s.as_bytes();
    assert!(b.len() == 5 && b[4] == 0x1e);
}
