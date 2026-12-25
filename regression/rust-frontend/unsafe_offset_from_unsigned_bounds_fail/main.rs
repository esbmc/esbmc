fn main() {
    let a = [1u32, 2];
    let p = a.as_ptr();
    let q = p.wrapping_add(3);
    let d = unsafe { q.offset_from_unsigned(p) };
    assert!(d == 3);
}
