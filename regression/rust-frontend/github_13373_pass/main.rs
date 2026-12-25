fn main() {
    let x = esbmc::any_u32();
    let read = (move || {
        let p = &raw const x;
        unsafe { *p }
    })();
    assert!(read == x);
}
