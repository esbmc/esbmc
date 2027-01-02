use std::collections::LinkedList;
fn main() {
    let x = esbmc::any_u8();
    let mut a = LinkedList::from([1u8]);
    let mut b = LinkedList::from([x]);
    a.append(&mut b);
    assert!(a.back() == Some(&1));
}
