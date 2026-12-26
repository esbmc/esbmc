enum E {
    A(u32, char),
    B(u8),
    C,
}
fn main() {
    let e = [E::A(1, 'a'), E::C];
    let p = (&raw const e[1]).cast::<u32>();
    let y = unsafe { p.add(2).read() };
    assert!(y == y);
}
