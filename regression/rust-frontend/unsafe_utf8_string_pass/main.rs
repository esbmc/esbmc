fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x >= 0x80 && x < 0xc0);
    let text = unsafe { String::from_utf8_unchecked(vec![0xc3, x, b'a']) };
    assert!(text.as_bytes()[1] == x && text.len() == 3);
}
