fn main() {
    let a = [1u16, 2];
    let b = [1u16, 2];
    let d = unsafe { b.as_ptr().offset_from(a.as_ptr()) };
    assert!(d != 12345);
}
