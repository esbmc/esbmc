fn main() {
    let a = [1u64, 2];
    let p = a.as_ptr();
    let q = unsafe { p.byte_add(12) };
    let d = unsafe { q.offset_from_unsigned(p) };
    assert!(d == 1);
}
