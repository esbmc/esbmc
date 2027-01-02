fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x >= 0x80 && x < 0xc0);
    let b = [b'a', 0xf0, 0x9f, x];
    let text = unsafe { std::str::from_utf8_unchecked(&b) };
    assert!(text.len() == b.len());
}
