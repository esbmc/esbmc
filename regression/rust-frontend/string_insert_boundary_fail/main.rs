fn main() {
    let mut s = String::from("a\u{e9}\u{20ac}");
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    s.insert(i, 'z');
}
