fn main() {
    let a = [1u32, 2];
    let p = a.as_ptr();
    let q = unsafe { p.byte_add(1) };
    let d = unsafe { q.offset_from(p) };
    assert!(d == 0);
}
