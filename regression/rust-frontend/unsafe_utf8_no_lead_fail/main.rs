fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x >= 0xf5);
    let b = [x, 0x90, 0x80, 0x80];
    let text = unsafe { std::str::from_utf8_unchecked(&b) };
    assert!(text.len() == b.len());
}
