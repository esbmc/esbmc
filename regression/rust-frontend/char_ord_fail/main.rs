fn main() {
    let a = esbmc::any_char();
    let b = esbmc::any_char();
    assert!(a.max(b) == a);
}
