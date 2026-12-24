fn main() {
    let mut s = String::from("a\u{e9}\u{20ac}");
    let i = esbmc::any_usize();
    esbmc::assume(i == 0 || i == 1 || i == 3);
    s.remove(i);
    let b = s.as_bytes();
    assert!(b[1] == 0xc3);
}
