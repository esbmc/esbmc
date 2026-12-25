fn main() {
    let (x, y) = (7u32, 8u32);
    let mut r = &x;
    let other = esbmc::any_bool();
    if other {
        unsafe { *(&raw mut r as *mut *const u32) = &y };
    }
    let s = r;
    assert!(*s == 7 + other as u32);
}
