fn main() {
    let a = [esbmc::any_u32(); 4];
    let p = &raw const a as *const u32;
    let v = unsafe { core::ptr::read(p.add(4)) };
    assert!(v == v);
}
