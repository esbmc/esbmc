fn main() {
    let p = 16usize as *const u32;
    let q = 8usize as *const u32;
    let d = unsafe { p.offset_from(q) };
    assert!(d == 2);
}
