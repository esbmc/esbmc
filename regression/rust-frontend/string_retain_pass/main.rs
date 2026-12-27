fn main() {
    let drop_a = esbmc::any_bool();
    let mut s = String::from("a\u{e9}\u{20ac}b");
    s.retain(|c| c != '\u{e9}' && !(drop_a && c == 'a'));
    if drop_a {
        assert!(s == "\u{20ac}b");
    } else {
        assert!(s == "a\u{20ac}b");
    }
}
