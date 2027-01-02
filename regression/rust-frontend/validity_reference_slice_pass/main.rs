fn main() {
    let values = [1u16, 2, 3];
    let mut s = &values[1..];
    unsafe { *(&raw mut s as *mut *const u16) = values.as_ptr() };
    let t = s;
    assert!(t[0] == 1 && t[1] == 2);
}
