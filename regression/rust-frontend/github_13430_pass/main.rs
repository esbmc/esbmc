fn main() {
    let bytes = [1u8, 2, 3, 4, 5];
    let k = esbmc::any_usize();
    esbmc::assume(k <= 1);
    let address = bytes.as_ptr().wrapping_add(k);
    let p = &raw const address as *const &[u8; 4];
    let r = unsafe { p.read() };
    assert!(r[3] == 4 + k as u8);
}
