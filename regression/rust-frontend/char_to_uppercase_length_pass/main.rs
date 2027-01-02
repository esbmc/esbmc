fn main() {
    let c = esbmc::any_char();
    let length = c.to_uppercase().len();
    assert!(length >= 1 && length <= 3);
    assert!(length == 1 || c >= 'ß' && c <= '\u{FB17}');
}
