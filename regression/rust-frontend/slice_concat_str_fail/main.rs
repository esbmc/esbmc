fn main() {
    let first = if esbmc::any_bool() { "ab" } else { "" };
    let s = [first, "c"].concat();
    assert!(s.len() == 3);
}
