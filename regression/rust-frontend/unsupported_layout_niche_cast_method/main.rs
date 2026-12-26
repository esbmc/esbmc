enum Void {}
enum E {
    A(char),
    B(Void),
    C,
}
fn main() {
    let e = [E::A('a'), E::C];
    let p = (&raw const e[1]).cast::<u32>();
    let y = unsafe { p.add(1).read() };
    assert!(y == y);
}
