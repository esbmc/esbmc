// Zero-sized fields take no room, in variants with and without data.
#[derive(Clone, Copy)]
struct Z;
enum E {
    A(Z, u16),
    B(Z),
    C { z: Z, a: u8, b: u32 },
}
fn zero(z: &mut Z) -> u32 {
    *z = Z;
    0
}
fn main() {
    let mut v = [E::A(Z, 5), E::B(Z), E::C { z: Z, a: 1, b: 9 }];
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    let s = match &mut v[i] {
        E::A(z, n) => *n as u32 + zero(z),
        E::B(z) => zero(z),
        E::C { z, a, b } => *a as u32 + *b + zero(z),
    };
    assert!(s == [5, 0, 10][i]);
    assert!(core::mem::size_of::<E>() == 8);
}
