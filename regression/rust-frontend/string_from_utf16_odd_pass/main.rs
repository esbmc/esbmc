#![feature(str_from_utf16_endian)]
fn main() {
    let s = [String::from_utf16le(&[0x41, 0, 0x41]), String::from_utf16be(&[0, 0x41, 0])];
    assert!(s[0].is_err() && s[1].is_err());
}
