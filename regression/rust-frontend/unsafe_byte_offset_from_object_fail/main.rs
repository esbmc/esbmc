fn main() {
    let a = [esbmc::any_u32(); 2];
    let b = [esbmc::any_u32(); 2];
    let p = &raw const a as *const u32;
    let q = &raw const b as *const u32;
    let d = unsafe { p.byte_offset_from(q) };
    let _ = d;
}
