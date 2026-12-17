fn main() {
    let mut x = esbmc::any_u8();
    let m = &raw mut x;
    unsafe { *m = 5 };
    assert!(x == 6);
}
