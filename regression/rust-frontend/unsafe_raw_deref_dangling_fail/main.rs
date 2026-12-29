fn main() {
    let p: *const u8;
    {
        let x = esbmc::any_u8();
        p = &raw const x;
    }
    let y = unsafe { *p };
    assert!(y == y);
}
