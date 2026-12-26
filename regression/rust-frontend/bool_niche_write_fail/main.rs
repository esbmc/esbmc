fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x <= 3);
    let mut o = Some(true);
    unsafe { *(&raw mut o as *mut u8) = x };
    match o {
        None => assert!(x == 2),
        Some(b) => assert!(b as u8 == x),
    }
}
