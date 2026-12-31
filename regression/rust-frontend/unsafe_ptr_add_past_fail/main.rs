fn main() {
    let a = [esbmc::any_u32(); 4];
    let p = &raw const a as *const u32;
    let i = esbmc::any_usize();
    esbmc::assume(i <= 5);
    let q = unsafe { p.add(i) };
    let _ = q;
}
