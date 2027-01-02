enum Void {}
enum E {
    A(char),
    B(Void),
    C,
}
fn main() {
    let e = [E::A('a'), E::C];
    let p = unsafe { (&raw const e[0]).byte_add(4) };
    assert!(matches!(unsafe { p.read() }, E::C));
}
