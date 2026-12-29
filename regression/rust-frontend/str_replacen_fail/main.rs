fn main() {
    let n = esbmc::any_usize();
    let s = "aba".replacen("a", "xy", n);
    assert!(s.len() < 5);
}
