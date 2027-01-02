fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x >= 0x80 && x < 0xc0);
    let b = [0xc3, 0xa9, x];
    let text = unsafe { std::str::from_utf8_unchecked(&b) };
    assert!(text.len() == b.len());
}
