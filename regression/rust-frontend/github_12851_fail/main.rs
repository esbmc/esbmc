#[derive(PartialEq, Clone, Copy)]
enum E {
    A(u8),
    B(u32),
    C,
}

fn main() {
    let v = vec![E::C, E::B(2)];
    assert!(v[1] == E::B(3));
    let _ = E::A(1);
}
