fn main() {
    let a = [esbmc::any_u32(); 4];
    let p = &raw const a as *const u32;
    let n = esbmc::any_usize();
    esbmc::assume(n <= 17);
    let q = unsafe { p.byte_add(n) };
    let _ = q;
}
