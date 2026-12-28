fn main() {
    let address = 0usize;
    let p = &raw const address as *const &u32;
    let r = unsafe { *p };
    assert!(r as *const u32 as usize == 0);
}
