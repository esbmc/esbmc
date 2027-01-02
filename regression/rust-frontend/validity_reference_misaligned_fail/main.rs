fn main() {
    let address = esbmc::any_usize();
    esbmc::assume(address % 4 != 0);
    let p = &raw const address as *const &u32;
    let r = unsafe { p.read() };
    assert!(r as *const u32 as usize == address);
}
