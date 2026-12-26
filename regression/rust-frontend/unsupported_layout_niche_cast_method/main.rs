enum E {
    A(char, u32, &'static u32),
    B(u32),
    C,
}
fn main() {
    let e = [E::A('a', 1, &1), E::C];
    let p = (&raw const e[1]).cast::<u32>();
    let y = unsafe { p.add(4).read() };
    assert!(y == y);
}
