fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 2);
    let p = &x as *const u8 as *const bool;
    let a = unsafe { p.read() };
    let b = unsafe { std::ptr::read_volatile(p) };
    assert!(a == b && a == (x == 1));
}
