fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x >= 0x80 && x < 0xa0);
    let b = [0xe0, x, 0x80];
    let text = unsafe { std::str::from_utf8_unchecked(&b) };
    assert!(text.len() == b.len());
}
