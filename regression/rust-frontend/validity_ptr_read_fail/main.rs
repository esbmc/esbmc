fn main() {
    let x = esbmc::any_u8();
    let b = unsafe { (&x as *const u8 as *const bool).read() };
    assert!(b || !b);
}
