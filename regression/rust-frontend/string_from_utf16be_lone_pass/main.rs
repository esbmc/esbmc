#![feature(str_from_utf16_endian)]
fn main() {
    let s = String::from_utf16be(&[0xdd, 0x1e]);
    assert!(s.is_err());
}
