// The type of a fn item is zero-sized.
fn id(x: u8) -> u8 {
    x
}
fn main() {
    let a = (id, 7u8);
    let p = &raw const a as *const u8;
    let q = p.wrapping_add(1);
    let y = unsafe { *q };
    assert!(y == y);
}
