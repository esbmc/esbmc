#![feature(str_from_utf16_endian)]
#[repr(align(2))]
struct Aligned([u8; 4]);

fn main() {
    let v = Aligned([b'a', 0, 0x00, 0xd8]);
    let s = String::from_utf16le_lossy(&v.0);
    let b = s.as_bytes();
    assert!(b.len() == 4 && b[0] == b'a' && b[1] == 0xef);
}
