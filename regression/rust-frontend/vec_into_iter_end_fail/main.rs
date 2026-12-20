// The iterator is exhausted after its only element.
fn main() {
    let mut v: Vec<u8> = Vec::new();
    v.push(3);
    let mut it = v.into_iter();
    it.next();
    assert!(it.next().is_some());
}
