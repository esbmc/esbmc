fn main() {
    let c = esbmc::any_char();
    let s = format!("{c:_^3}");
    assert!(s.len() == 2 + c.len_utf8());
    assert!(s.as_bytes()[0] == b'_' && s.as_bytes()[1 + c.len_utf8()] == b'_');
}
