fn main() {
    let values = [1u16, 2, 3];
    let mut s = &values[..2];
    unsafe {
        let p = &raw mut s as *mut *const u8;
        *p = (*p).add(1);
    }
    let t = s;
    assert!(t.len() == 2);
}
