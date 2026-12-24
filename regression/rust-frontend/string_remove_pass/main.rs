fn main() {
    let mut s = String::from("a\u{e9}\u{20ac}");
    let i = esbmc::any_usize();
    esbmc::assume(i == 0 || i == 1 || i == 3);
    let c = s.remove(i);
    let b = s.as_bytes();
    assert!(b.len() == 6 - c.len_utf8());
    assert!(i != 0 || c == 'a' && b[0] == 0xc3 && b[4] == 0xac);
    assert!(i != 1 || c == '\u{e9}' && b[0] == b'a' && b[1] == 0xe2 && b[3] == 0xac);
    assert!(i != 3 || c == '\u{20ac}' && b[2] == 0xa9);
}
