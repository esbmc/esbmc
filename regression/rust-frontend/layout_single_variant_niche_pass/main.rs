// The tag of the `Option` is the reference in the payload of the inner enum.
enum E {
    A(u8, &'static u16),
}
static K: u16 = 3;
fn make(some: bool, n: u8) -> Option<E> {
    some.then_some(E::A(n, &K))
}
fn main() {
    let (some, n) = (esbmc::any_bool(), esbmc::any_u8());
    let v = vec![make(some, n), None];
    assert!(v[0].is_some() == some && v[1].is_none());
    if let Some(E::A(x, k)) = &v[0] {
        assert!(*x == n && **k == 3);
    }
    let p = &raw const v[1] as *const *const u16;
    assert!(unsafe { p.read() }.is_null());
    assert!(size_of::<Option<E>>() == 16);
}
