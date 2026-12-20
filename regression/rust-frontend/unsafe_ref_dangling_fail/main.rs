fn main() {
    let p: *const u32;
    {
        let x = esbmc::any_u32();
        p = &raw const x;
    }
    let _r: &u32 = unsafe { &*p };
}
