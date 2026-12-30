// The dereference of a box of a slice, in a crate with `unsafe` code.
fn main() {
    let x = esbmc::any_u8();
    let mut b: Box<[u8]> = Box::new([x, 5]);
    b[1] = 6;
    let p = &raw const b[0];
    assert!(unsafe { *p } == x && b[1] == 6 && b.len() == 2);
}
