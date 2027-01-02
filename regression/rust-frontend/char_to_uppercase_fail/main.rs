fn main() {
    let c = esbmc::any_char();
    esbmc::assume(c > '\u{FFFF}');
    let first = c.to_uppercase().next();
    assert!(first == Some(c));
}
