fn main() {
    let c = esbmc::any_char();
    let s = format!("{c}!");
    assert!(s.len() == c.len_utf8() + 1);
    assert!(s.as_bytes()[c.len_utf8()] == b'!');
}
