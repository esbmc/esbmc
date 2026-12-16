fn main() {
    let a = [esbmc::any_u8(); 4];
    let p = &raw const a as *const u8;
    let q = unsafe { p.sub(1) };
    let _ = q;
}
