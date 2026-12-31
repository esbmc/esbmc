// esbmc#12851: the elements of the buffer are 8 bytes apart, as in Rust.
#[derive(PartialEq, Clone, Copy)]
enum E {
    A(u8),
    B(u32),
    C,
}
fn main() {
    let (a, b) = (esbmc::any_u8(), esbmc::any_u32());
    let v = vec![E::C, E::B(b), E::A(a)];
    assert!(core::mem::size_of::<E>() == 8);
    assert!(v[0] == E::C);
    assert!(v[1] == E::B(b));
    assert!(v[2] == E::A(a));
}
