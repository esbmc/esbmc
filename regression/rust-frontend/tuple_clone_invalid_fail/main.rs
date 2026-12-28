fn main() {
    let mut t = (1u8, 'a');
    unsafe { *(&raw mut t.1 as *mut u32) = esbmc::any_u32() };
    let r = &t;
    let _c = Clone::clone(r);
}
