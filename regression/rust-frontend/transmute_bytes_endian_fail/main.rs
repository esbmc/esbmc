fn main() {
    let x: u32 = 0x12345678;
    let b = x.to_le_bytes();
    assert!(b[0] == 0x12);
}
