fn main() {
    let c = esbmc::any_char();
    assert!(c != '\u{10FFFF}');
}
