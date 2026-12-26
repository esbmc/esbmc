fn main() {
    let mut b = true;
    let x = esbmc::any_u8();
    esbmc::assume(x <= 1);
    unsafe { *(&raw mut b as *mut u8) = x };
    let c = b;
    assert!(c as u8 == x);
}
