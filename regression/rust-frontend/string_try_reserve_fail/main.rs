fn main() {
    let n = esbmc::any_usize();
    let mut text = String::new();
    assert!(text.try_reserve(n).is_ok());
}
