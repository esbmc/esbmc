fn main() {
    let values = [1u16, 2];
    let mut s = &values[..];
    unsafe { *(&raw mut s as *mut usize) = 0 };
    let t = s;
    assert!(t.len() == 2);
}
