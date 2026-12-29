fn main() {
    let (mut a, mut b) = (false, true);
    let x = esbmc::any_u8();
    esbmc::assume(x <= 1);
    unsafe { *(&raw mut a as *mut u8) = x };
    std::mem::swap(&mut a, &mut b);
    assert!(a && b == (x == 1));
}
