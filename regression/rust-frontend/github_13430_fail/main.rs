fn main() {
    let address = 4usize;
    let p = &raw const address as *const &u32;
    // No allocation is at address 4.
    let r = unsafe { p.read() };
    assert!(r as *const u32 as usize == 4);
}
