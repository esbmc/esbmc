fn main() {
    let a = [1u32, 2];
    let p = a.as_ptr();
    let q = p.wrapping_add(100);
    let d = unsafe { q.offset_from(p) };
    assert!(d == 100);
}
