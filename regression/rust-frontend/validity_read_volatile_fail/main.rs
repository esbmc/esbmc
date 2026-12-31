fn main() {
    let x = esbmc::any_u8();
    let b = unsafe { std::ptr::read_volatile(&x as *const u8 as *const bool) };
    assert!(b || !b);
}
