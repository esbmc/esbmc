fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x >= 0xc0 && x < 0xc2);
    let b = [x, 0x80];
    let text = unsafe { std::str::from_utf8_unchecked(&b) };
    assert!(text.len() == b.len());
}
