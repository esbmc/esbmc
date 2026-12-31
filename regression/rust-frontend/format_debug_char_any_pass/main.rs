// Any of the characters, with the ranges of all planes.
fn main() {
    let c = esbmc::any_char();
    esbmc::assume(c >= '\u{20000}');
    let text = format!("{c:?}");
    assert!(text.len() == 6 || text.len() == 11 || text.len() == 12);
}
