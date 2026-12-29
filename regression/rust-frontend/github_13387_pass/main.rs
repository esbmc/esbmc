fn main() {
    let x = 7u32;
    let slot = &x;
    let p = &raw const slot as *const &u32;
    let r = unsafe { p.read() };
    assert!(*r == 7);
}
