fn main() {
    let bad = [0x61u8, 0xFF];
    let e = std::str::from_utf8(&bad).unwrap_err();
    assert!(e.valid_up_to() == 2);
}
