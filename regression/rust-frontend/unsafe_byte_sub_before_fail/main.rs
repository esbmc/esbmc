fn main() {
    let a = [esbmc::any_u32(); 4];
    let p = &raw const a as *const u32;
    let q = unsafe { p.byte_add(4) };
    let n = esbmc::any_usize();
    esbmc::assume(n <= 5);
    let r = unsafe { q.byte_sub(n) };
    let _ = r;
}
