fn main() {
    let mut y = esbmc::any_u32();
    let p: *mut u32;
    {
        let mut x = esbmc::any_u32();
        p = &raw mut x;
    }
    unsafe { core::mem::swap(&mut *p, &mut y) };
}
