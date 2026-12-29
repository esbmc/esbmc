fn main() {
    let a = [1u32, 2];
    let p = a.as_ptr();
    let q = p.wrapping_sub(1);
    let d = unsafe { p.offset_from(q) };
    assert!(d == 1);
}
