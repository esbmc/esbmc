fn main() {
    let c = esbmc::any_char();
    assert!("a\u{e9}".contains(c) == (c == 'a' || c == '\u{e9}'));
}
