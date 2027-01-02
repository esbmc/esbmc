fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 0x80);
    let mut b = [0xe2, 0x82, x];
    let text = unsafe { str::from_utf8_unchecked_mut(&mut b) };
    assert!(text.len() == 3);
}
