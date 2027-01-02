fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 2);
    let b = unsafe { *(&x as *const u8 as *const bool) };
    assert!(b == (x == 1));
}
