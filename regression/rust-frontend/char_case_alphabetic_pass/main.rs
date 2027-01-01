fn main() {
    let c = esbmc::any_char();
    if c.is_lowercase() || c.is_uppercase() {
        assert!(c.is_alphabetic());
    }
}
