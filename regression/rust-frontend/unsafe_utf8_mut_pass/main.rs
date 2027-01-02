fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x >= b'a' && x <= b'z');
    let mut b = [0xc3, 0xa9, x];
    let text = unsafe { std::str::from_utf8_unchecked_mut(&mut b) };
    text.make_ascii_uppercase();
    assert!(b == [0xc3, 0xa9, x - 32]);
}
