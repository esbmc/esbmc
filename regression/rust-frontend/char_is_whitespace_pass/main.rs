fn main() {
    let c = esbmc::any_char();
    if c.is_whitespace() {
        assert!(!c.is_alphanumeric());
        assert!(c <= '\u{3000}');
    }
}
