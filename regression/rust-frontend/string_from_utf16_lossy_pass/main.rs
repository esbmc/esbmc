fn main() {
    let s = String::from_utf16_lossy(&[0xd834, 0x41]);
    let b = s.as_bytes();
    assert!(b.len() == 4 && b[0] == 0xef && b[2] == 0xbd && b[3] == 0x41);
}
