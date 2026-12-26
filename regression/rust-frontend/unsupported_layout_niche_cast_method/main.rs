enum E {
    A(char, u32),
    B(u32),
    C,
}
fn main() {
    let e = [E::A('a', 1), E::C];
    let p = (&raw const e[1]).cast::<u32>();
    let y = unsafe { p.add(2).read() };
    assert!(y == y);
}
