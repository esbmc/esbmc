fn main() {
    let x = 7u32;
    let slot = 0usize;
    let p = &raw const slot as *const &u32;
    let r = unsafe { p.read() };
    assert!(r as *const u32 as usize == 0 && x == 7);
}
