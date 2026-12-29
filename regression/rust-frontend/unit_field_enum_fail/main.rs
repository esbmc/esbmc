#[repr(u8)]
enum E {
    A((), u8),
    #[allow(dead_code)]
    B,
}
fn main() {
    let e = E::A((), 1);
    let p = &raw const e as *const u8;
    let y = unsafe { *p.wrapping_add(2) };
    assert!(y == y);
    assert!(matches!(e, E::A((), 1)));
}
