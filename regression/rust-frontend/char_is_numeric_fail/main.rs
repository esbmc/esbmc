fn main() {
    let c = esbmc::any_char();
    // '²' and others are numeric too.
    assert!(!c.is_numeric() || c.is_ascii_digit() || c >= '³');
}
