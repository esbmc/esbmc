fn main() {
    let x = 2u8;
    let b = unsafe { *(&x as *const u8 as *const bool) };
    assert!(b || !b);
}
