fn main() {
    let c = esbmc::any_char();
    // The last letter is U+33479.
    assert!(!c.is_alphabetic() || c < '\u{33479}');
}
