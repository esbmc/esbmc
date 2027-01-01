fn main() {
    let c = esbmc::any_char();
    // Many letters have no case, such as 'あ'.
    if c.is_alphabetic() {
        assert!(c.is_lowercase() || c.is_uppercase());
    }
}
