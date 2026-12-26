enum E {
    A(u32, char),
    B(u8),
    C,
}
fn main() {
    let e = [E::A(1, 'a'), E::C];
    let p = unsafe { (&raw const e[0]).byte_add(8) };
    assert!(matches!(unsafe { p.read() }, E::C));
}
