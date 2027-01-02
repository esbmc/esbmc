fn main() {
    let a = [esbmc::any_u32(); 4];
    let p = &raw const a as *const u32;
    let n = esbmc::any_isize();
    esbmc::assume(n >= -1 && n <= 16);
    let q = unsafe { p.byte_offset(n) };
    let _ = q;
}
