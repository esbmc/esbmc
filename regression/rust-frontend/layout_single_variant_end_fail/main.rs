// The enum has no tag, so it is 1 byte long.
enum E {
    A(u8),
}
fn main() {
    let e = E::A(1);
    let p = &raw const e as *const u8;
    let y = unsafe { p.add(1).read() };
    assert!(y == y);
    let E::A(_x) = e;
}
