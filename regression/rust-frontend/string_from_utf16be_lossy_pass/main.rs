#![feature(str_from_utf16_endian)]
fn main() {
    let s = String::from_utf16be_lossy(&[0xd8, 0, 0, 0x41, 0]);
    let b = s.as_bytes();
    assert!(b.len() == 7 && b[2] == 0xbd && b[3] == 0x41 && b[6] == 0xbd);
}
