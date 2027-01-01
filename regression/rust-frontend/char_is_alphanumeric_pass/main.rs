fn main() {
    let c = esbmc::any_char();
    assert!(c.is_alphanumeric() == (c.is_alphabetic() || c.is_numeric()));
}
