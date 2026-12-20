fn main() {
    let mut bytes = [0x61u8, 0x62];
    let s = std::str::from_utf8_mut(&mut bytes).unwrap();
    assert!(s.len() == 2);
}
