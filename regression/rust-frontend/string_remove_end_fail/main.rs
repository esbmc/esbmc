fn main() {
    let mut s = String::from("a\u{e9}");
    let i = esbmc::any_usize();
    esbmc::assume(i == 1 || i == 3);
    s.remove(i);
}
