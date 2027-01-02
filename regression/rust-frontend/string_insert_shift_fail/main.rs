fn main() {
    let mut s = String::from("a\u{e9}\u{20ac}");
    let i = esbmc::any_usize();
    esbmc::assume(i == 0 || i == 1 || i == 3);
    let old = s.as_bytes()[i + 1];
    s.insert(i, 'z');
    assert!(s.as_bytes()[i + 1] == old);
}
