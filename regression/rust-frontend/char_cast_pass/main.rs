fn main() {
    let c = esbmc::any_char();
    let n = c as u32;
    let b = c as u8;
    let s = c as i8;
    assert!(b as u32 == n & 0xFF);
    if c == '\u{FF}' {
        assert!(s == -1);
    }
    if c == '\u{1F600}' {
        assert!(b == 0x00 && c as u16 == 0xF600);
    }
    assert!(c as u64 == n as u64);
}
