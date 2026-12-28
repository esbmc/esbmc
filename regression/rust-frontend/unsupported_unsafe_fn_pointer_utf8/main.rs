fn main() {
    let b = [esbmc::any_u8()];
    let f: unsafe fn(&[u8]) -> &str = std::str::from_utf8_unchecked;
    let s = unsafe { f(&b) };
    assert!(s.len() == 1);
}
