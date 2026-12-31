fn main() {
    let address = esbmc::any_usize();
    let p = &raw const address as *const *const u32;
    let r = unsafe { p.read() };
    assert!(r as usize == address);
}
