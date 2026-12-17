fn main() {
    let a = [esbmc::any_u32(); 2];
    let p = &raw const a as *const u8;
    let q = unsafe { p.add(1) } as *const u32;
    let v = unsafe { core::ptr::read(q) };
    assert!(v == v);
}
