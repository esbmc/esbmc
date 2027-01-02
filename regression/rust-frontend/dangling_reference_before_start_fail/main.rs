fn main() {
    let bytes = [1u8, 2, 3, 4, 5];
    let address = bytes.as_ptr().wrapping_sub(1);
    esbmc::assume(!address.is_null());
    let p = &raw const address as *const &[u8; 4];
    // Only the first byte is outside.
    let r = unsafe { p.read() };
    assert!(r[1] == 1);
}
