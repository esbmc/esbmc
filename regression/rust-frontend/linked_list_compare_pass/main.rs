use std::collections::LinkedList;
fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u8();
    let a = LinkedList::from([1, x]);
    let mut b = a.clone();
    assert!(a == b);
    *b.back_mut().unwrap() = y;
    assert!((a == b) == (x == y));
    assert!((a < b) == (x < y));
    b.clone_from(&a);
    assert!(a == b && b.back() == Some(&x));
}
