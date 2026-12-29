fn main() {
    let (x, y) = (1u32, 2u32);
    let (mut a, mut b) = (&x, &y);
    let same = esbmc::any_bool();
    if same {
        unsafe { *(&raw mut a as *mut *const u32) = &raw const y };
    }
    std::mem::swap(&mut a, &mut b);
    assert!(*a == 2 && *b == if same { 2 } else { 1 });
}
