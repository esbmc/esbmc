fn main() {
    let a = [esbmc::any_u32(); 4];
    let p = &raw const a as *const u32;
    let q = unsafe { p.byte_add(1) };
    assert!(q == unsafe { p.add(1) });
}
