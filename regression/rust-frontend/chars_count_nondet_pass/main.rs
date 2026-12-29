fn main() {
    let bytes = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let s = match core::str::from_utf8(&bytes) {
        Ok(s) => s,
        Err(_) => return,
    };
    let mut leading = 0;
    let mut i = 0;
    while i < 3 {
        if bytes[i] & 0xC0 != 0x80 {
            leading += 1;
        }
        i += 1;
    }
    assert_eq!(s.chars().count(), leading);
    assert!(s.chars().count() <= s.len());
}
