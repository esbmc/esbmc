fn main() {
    let mut b = true;
    let p = &raw mut b as *mut u8;
    let x = esbmc::any_u8();
    unsafe { *p = x };
    let y = unsafe { *p };
    assert!(y <= 1);
}
