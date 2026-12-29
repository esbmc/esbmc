#[derive(Clone, Copy, PartialEq)]
enum E {
    A(u8),
    B(u32),
    C,
}
fn main() {
    let a = E::A(esbmc::any_u8());
    let mut v = vec![a, E::C, E::B(7)];
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    let old = [a, E::C, E::B(7)];
    assert!(v.swap_remove(i) == old[i] && v.len() == 2);
    assert!(i == 2 || v[i] == E::B(7));
}
