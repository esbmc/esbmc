fn main() {
    let s = if esbmc::any_bool() { "h\u{e9}llo" } else { "hello" };
    assert!(s == "hello" || s.len() == 6);
}
