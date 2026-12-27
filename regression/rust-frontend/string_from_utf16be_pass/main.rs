#![feature(str_from_utf16_endian)]
fn main() {
    let s = String::from_utf16be(&[0, 0x41, 0xd8, 0x34, 0xdd, 0x1e]).unwrap_or_default();
    let b = s.as_bytes();
    assert!(b.len() == 5 && b[0] == 0x41 && b[1] == 0xf0 && b[4] == 0x9e);
}
