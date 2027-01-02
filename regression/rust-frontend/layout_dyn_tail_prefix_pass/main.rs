// rustc may reorder the fields before the unsized tail; the concrete struct and
// its `dyn` view must agree on where they are.
trait V {
    fn get(&self) -> u32;
}
impl V for u32 {
    fn get(&self) -> u32 {
        *self
    }
}
struct S<T: ?Sized> {
    a: u8,
    b: u32,
    c: u8,
    v: T,
}
fn main() {
    let (a, b, c, v) = (esbmc::any_u8(), esbmc::any_u32(), esbmc::any_u8(), esbmc::any_u32());
    let s = S { a, b, c, v };
    let d: &S<dyn V> = &s;
    assert!(d.a == a && d.b == b && d.c == c);
    assert!(d.v.get() == v);
}
