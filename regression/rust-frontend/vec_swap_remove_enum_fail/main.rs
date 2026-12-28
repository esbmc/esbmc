#[derive(Clone, Copy, PartialEq)]
enum E {
    A(u8),
    B(u32),
    C,
}
fn main() {
    let a = E::A(esbmc::any_u8());
    let mut v = vec![a, E::C, E::B(7)];
    v.swap_remove(0);
    assert!(v[0] == a);
}
