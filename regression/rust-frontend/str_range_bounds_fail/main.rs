fn main() {
    let s = "abc";
    let i = esbmc::any_usize();
    esbmc::assume(i <= 4);
    let t = &s[i..];
    assert!(t.len() == 3 - i);
}
