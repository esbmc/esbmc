fn main() {
    let x = 7u32;
    let mut o = Some(&x);
    let null = esbmc::any_bool();
    if null {
        unsafe { *(&raw mut o as *mut usize) = 0 };
    }
    let p = o;
    assert!(p.is_none() == null);
}
