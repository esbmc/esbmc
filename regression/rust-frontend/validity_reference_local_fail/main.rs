fn main() {
    let mut x = 7u32;
    let mut r = &mut x;
    let null = esbmc::any_bool();
    if null {
        unsafe { *(&raw mut r as *mut usize) = 0 };
    }
    let s = r;
    assert!(null || *s == 7);
}
