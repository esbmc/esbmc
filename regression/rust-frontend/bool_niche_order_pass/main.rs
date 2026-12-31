// core's ordering of slices transmutes a `ControlFlow<bool>` to a `u8`.
fn main() {
    let a = [esbmc::any_u8(), 2, 3];
    let b = [esbmc::any_u8(), 2, 4];
    let p = &raw const a;
    assert!((unsafe { *p } < b) == (a[0] <= b[0]));
}
