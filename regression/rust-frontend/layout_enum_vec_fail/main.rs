#[derive(PartialEq, Clone, Copy)]
enum E {
    A(u8),
    B(u32),
    C,
}
fn main() {
    let v = vec![E::C, E::B(2), E::A(3)];
    assert!(v[1] == E::B(3));
}
