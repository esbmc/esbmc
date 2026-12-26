// The payload `((), u8)` starts right after the tag.
#[repr(u8)]
enum E {
    A((), u8),
    #[allow(dead_code)]
    B,
}
fn main() {
    let x = esbmc::any_u8();
    let e = E::A((), x);
    let p = &raw const e as *const u8;
    assert!(unsafe { *p } == 0);
    assert!(unsafe { *p.add(1) } == x);
    assert!(matches!(e, E::A((), y) if y == x));
}
