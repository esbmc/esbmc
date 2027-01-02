fn main() {
    let buf = [esbmc::any_u32(); 4];
    let p = &raw const buf as *const u32;
    let q = unsafe { p.add(3) };
    assert!(q as usize - p as usize == 13);
}
