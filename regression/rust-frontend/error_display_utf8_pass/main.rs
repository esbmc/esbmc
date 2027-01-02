fn main() {
    let text = std::str::from_utf8(&[b'a', 0xFF]).unwrap_err().to_string();
    assert!(text == "invalid utf-8 sequence of 1 bytes from index 1");
    let text = String::from_utf8(vec![0xE2, 0x82]).unwrap_err().to_string();
    assert!(text == "incomplete utf-8 byte sequence from index 0");
}
