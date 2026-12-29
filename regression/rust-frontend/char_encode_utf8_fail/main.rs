fn main() {
    let c = esbmc::any_char();
    let mut buf = [0u8; 4];
    let s = c.encode_utf8(&mut buf);
    assert!(s.len() == 1);
}
