enum E {
    A(char, u32, &'static u32),
    B(u32),
    C,
}
fn main() {
    let e = [E::A('a', 1, &1), E::C];
    let p = unsafe { (&raw const e[0]).byte_add(16) };
    assert!(matches!(unsafe { p.read() }, E::C));
}
