fn main() {
    let p: *const u8;
    {
        let x = esbmc::any_u8();
        p = &raw const x;
    }
    let q = unsafe { p.add(1) };
    let _ = q;
}
