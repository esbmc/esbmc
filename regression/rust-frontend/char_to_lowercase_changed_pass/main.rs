fn main() {
    let c = esbmc::any_char();
    if c.is_lowercase() {
        assert!(c.to_lowercase().next() == Some(c));
    }
}
