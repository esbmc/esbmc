fn main() {
    let c = esbmc::any_char();
    // U+0085 and U+00A0 are white space, among others.
    assert!(!c.is_whitespace() || c.is_ascii() || c > '\u{A0}');
}
