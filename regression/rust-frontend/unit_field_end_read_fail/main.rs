// The first byte past the end, which the last `()` would occupy as a byte.
fn main() {
    let a = (7u8, ());
    let p = &raw const a as *const u8;
    let q = p.wrapping_add(1);
    let y = unsafe { *q };
    assert!(y == y);
}
