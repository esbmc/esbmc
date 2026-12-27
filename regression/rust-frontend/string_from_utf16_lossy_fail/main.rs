fn main() {
    let s = String::from_utf16_lossy(&[0xd834, 0x41]);
    let b = s.as_bytes();
    assert!(b.len() == 1);
}
