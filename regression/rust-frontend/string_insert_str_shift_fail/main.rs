fn main() {
    let mut s = String::from("a\u{e9}\u{20ac}");
    let i = esbmc::any_usize();
    esbmc::assume(i == 0 || i == 1);
    let old = s.as_bytes()[i + 3];
    s.insert_str(i, "\u{e9}z");
    assert!(s.as_bytes()[i + 3] == old);
}
