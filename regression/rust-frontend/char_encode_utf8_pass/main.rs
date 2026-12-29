fn main() {
    let c = esbmc::any_char();
    let mut buf = [0u8; 4];
    let s = c.encode_utf8(&mut buf);
    assert!(s.len() == c.len_utf8());
    assert!(s.chars().next() == Some(c));
    let b = s.as_bytes();
    let u = c as u32;
    if u < 0x80 {
        assert!(b.len() == 1 && b[0] as u32 == u);
    } else if u < 0x800 {
        assert!(b.len() == 2 && b[0] as u32 == 0xC0 | (u >> 6));
    } else if u < 0x10000 {
        assert!(b.len() == 3 && b[0] as u32 == 0xE0 | (u >> 12));
    } else {
        assert!(b.len() == 4 && b[0] as u32 == 0xF0 | (u >> 18));
    }
}
