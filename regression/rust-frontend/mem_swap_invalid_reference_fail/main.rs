fn main() {
    let (x, y) = (1u32, 2u32);
    let (mut a, mut b) = (&x, &y);
    let null = esbmc::any_bool();
    if null {
        unsafe { *(&raw mut a as *mut *const u32) = std::ptr::null() };
    }
    std::mem::swap(&mut a, &mut b);
    b = a;
    assert!(*a == 2 && *b == 2);
}
