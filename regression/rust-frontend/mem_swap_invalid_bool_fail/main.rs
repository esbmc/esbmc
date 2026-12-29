fn main() {
    let (mut a, mut b) = (false, true);
    let x = esbmc::any_u8();
    unsafe { *(&raw mut a as *mut u8) = x };
    std::mem::swap(&mut a, &mut b);
    a = false;
    b = false;
    assert!(!a && !b);
}
