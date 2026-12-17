fn main() {
    let s = "aé€";
    let mut bytes = 0u32;
    for b in s.bytes() {
        bytes += b as u32;
    }
    assert!(bytes == 0x61 + 0xC3 + 0xA9 + 0xE2 + 0x82 + 0xAC);
    let v: u32 = s.chars().map(|c| c as u32).sum();
    assert!(v == 0x61 + 0xE9 + 0x20AC);
    assert!(s.chars().rev().next() == Some('€'));
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    let mut k = 0;
    for c in s.chars() {
        if k == i {
            assert!(c.len_utf8() == i + 1);
        }
        k += 1;
    }
    assert!(k == 3);
}
