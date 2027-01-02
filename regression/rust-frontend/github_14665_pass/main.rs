#[derive(Clone, Copy, PartialEq)]
enum E {
    A(u8),
}
#[derive(Clone, Copy, PartialEq)]
enum P {
    A(u8, u32, u8),
}
fn main() {
    let (a, b) = (esbmc::any_u8(), esbmc::any_u8());
    let mut v = vec![E::A(a), E::A(b)];
    let E::A(x) = unsafe { *v.as_ptr().add(1) };
    assert!(x == b);
    v.push(E::A(7));
    v.insert(1, E::A(8));
    assert!(v.remove(0) == E::A(a) && v[1] == E::A(b) && v.len() == 3);

    let mut w = vec![P::A(a, 1, b)];
    w.push(P::A(b, 2, a));
    let P::A(x, y, z) = w[1];
    assert!(x == b && y == 2 && z == a);
}
