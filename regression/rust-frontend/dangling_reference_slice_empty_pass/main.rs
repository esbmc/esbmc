fn main() {
    let values = [1u32, 2];
    let mut s = &values[2..];
    unsafe { *(&raw mut s as *mut usize) = 8 };
    let t = s;
    assert!(t.is_empty());
}
