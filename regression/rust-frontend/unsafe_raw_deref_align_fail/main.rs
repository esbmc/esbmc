fn main() {
    let a = [esbmc::any_u8(); 8];
    let p = (&raw const a[1]) as *const u16;
    let y = unsafe { *p };
    assert!(y == y);
}
