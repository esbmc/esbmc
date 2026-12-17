fn main() {
    let a = [esbmc::any_u32(); 4];
    let p = (a.as_ptr() as *const u8).wrapping_add(1) as *const u32;
    let _r: &u32 = unsafe { &*p };
}
