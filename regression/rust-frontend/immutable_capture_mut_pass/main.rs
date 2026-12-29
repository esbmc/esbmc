fn main() {
    let mut x = esbmc::any_u32();
    let read = (move || {
        let p = &raw mut x;
        unsafe { *p = 1 };
        x
    })();
    assert!(read == 1);
}
