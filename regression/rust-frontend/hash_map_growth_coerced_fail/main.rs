use std::collections::HashMap;

// The address of an entry is kept without naming the type of a raw pointer.
trait Address {
    type Pointer: PartialEq;
}
impl Address for () {
    type Pointer = *const u64;
}
struct Kept<A: Address>(A::Pointer);
impl<A: Address> Kept<A> {
    fn is(&self, p: A::Pointer) -> bool {
        self.0 == p
    }
}
fn main() {
    let mut m = HashMap::from([(0u8, 5u64), (1, 6), (2, 7)]);
    let kept = Kept::<()>(&m[&0]);
    m.entry(3).or_insert(8);
    assert!(kept.is(&m[&0]));
}
