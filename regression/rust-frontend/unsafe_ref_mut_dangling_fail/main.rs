fn main() {
    let p: *mut u32;
    {
        let mut x = esbmc::any_u32();
        p = &raw mut x;
    }
    let _r: &mut u32 = unsafe { &mut *p };
}
