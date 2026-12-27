fn main() {
    let n = 7u8;
    // 4 bytes.
    assert!(format!("ab{n}").capacity() >= 5);
}
