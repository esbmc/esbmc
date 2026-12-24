fn main() {
    let mut s = String::from("a\u{e9}\u{20ac}");
    let i = esbmc::any_usize();
    esbmc::assume(i == 0 || i == 1 || i == 3);
    s.insert(i, 'z');
    let b = s.as_bytes();
    assert!(b.len() == 7 && b[i] == b'z' && b[6] == 0xac);
    assert!(b[0] == if i == 0 { b'z' } else { b'a' });
}
