fn main() {
    let mut t = (1u8, 'a');
    let b = esbmc::any_u32();
    esbmc::assume(b < 0xD800);
    unsafe { *(&raw mut t.1 as *mut u32) = b };
    let r = &t;
    let c = Clone::clone(r);
    assert!(c.0 == 1 && c.1 as u32 == b);
}
