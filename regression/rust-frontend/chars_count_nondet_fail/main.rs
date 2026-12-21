fn main() {
    let bytes = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let s = match core::str::from_utf8(&bytes) {
        Ok(s) => s,
        Err(_) => return,
    };
    assert_eq!(s.chars().count(), s.len());
}
