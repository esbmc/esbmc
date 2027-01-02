fn main() {
    let mut s = String::from("a\u{e9}\u{20ac}");
    let i = esbmc::any_usize();
    esbmc::assume(i == 0 || i == 1 || i == 3);
    s.insert_str(i, "\u{e9}z");
    let b = s.as_bytes();
    assert!(b.len() == 9 && b[i] == 0xc3 && b[i + 2] == b'z' && b[8] == 0xac);
}
