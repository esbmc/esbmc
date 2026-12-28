trait Value {
    fn get(&self) -> u8;
}
impl Value for u8 {
    fn get(&self) -> u8 {
        *self
    }
}
struct S<T: ?Sized> {
    head: u8,
    tail: T,
}
const C: &S<dyn Value> = &S { head: 4, tail: 5u8 };

fn main() {
    assert!(C.head == 4 && C.tail.get() == 5);
}
