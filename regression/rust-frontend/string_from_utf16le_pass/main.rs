#![feature(str_from_utf16_endian)]
#[repr(align(2))]
struct Aligned([u8; 2]);
fn main() {
    let v = Aligned([0xac, 0x20]);
    let s = String::from_utf16le(&v.0).unwrap_or_default();
    let b = s.as_bytes();
    assert!(b.len() == 3 && b[0] == 0xe2 && b[2] == 0xac);
}
