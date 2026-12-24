// `y` may be given the storage `x` had. No `unsafe` is needed to observe it.
fn main() {
    let p: *const u32;
    {
        let x = 1u32;
        p = &x;
    }
    let y = 2u32;
    assert!(p != &raw const y);
}
