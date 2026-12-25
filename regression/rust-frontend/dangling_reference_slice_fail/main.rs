fn main() {
    let values = [1u16, 2, 3];
    let mut s = &values[1..];
    // Two elements from the last one on.
    unsafe { *(&raw mut s as *mut *const u16) = values.as_ptr().wrapping_add(2) };
    let t = s;
    assert!(t.len() == 2);
}
