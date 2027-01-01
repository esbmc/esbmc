fn main() {
    let c = esbmc::any_char();
    // Roman numerals, such as 'Ⅷ', are both.
    if c.is_alphanumeric() {
        assert!(c.is_alphabetic() != c.is_numeric());
    }
}
