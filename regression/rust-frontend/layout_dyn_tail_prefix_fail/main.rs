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
    let s = S { a: 1, b: 2, c: 3, v: 4u32 };
    let d: &S<dyn V> = &s;
    assert!(d.b == 2 && d.v.get() == 4);
    assert!(d.a == d.c);
}
