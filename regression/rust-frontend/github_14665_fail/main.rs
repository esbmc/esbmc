enum E {
    A(u8),
}
fn main() {
    let v = vec![E::A(1), E::A(esbmc::any_u8())];
    let E::A(x) = unsafe { &*v.as_ptr().add(1) };
    let x = *x;
    assert!(x != 7);
}
