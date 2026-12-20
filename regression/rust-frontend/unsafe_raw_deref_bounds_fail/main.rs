fn main() {
    let x = [esbmc::any_u8(); 2];
    let p = &raw const x as *const [u8; 4];
    let y = unsafe { *p };
    assert!(y == y);
}
