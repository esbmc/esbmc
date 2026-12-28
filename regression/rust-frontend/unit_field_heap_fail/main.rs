// The heap object takes the size of the value too.
fn main() {
    let b = Box::new((7u16, ()));
    let p = &raw const *b as *const u8;
    let q = p.wrapping_add(2);
    let y = unsafe { *q };
    assert!(y == y);
}
