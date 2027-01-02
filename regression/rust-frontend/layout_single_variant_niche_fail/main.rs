enum E {
    A(u8, &'static u16),
}
static K: u16 = 3;
fn main() {
    let some = esbmc::any_bool();
    let v = vec![some.then_some(E::A(1, &K)), None];
    let p = &raw const v[0] as *const *const u16;
    assert!(unsafe { p.read() }.is_null() != some);
    assert!(v[0].is_some());
}
