use std::collections::LinkedList;
fn main() {
    let x = esbmc::any_u8();
    let mut list = LinkedList::from([x]);
    *list.front_mut().unwrap() = 5;
    assert!(list.back() == Some(&x));
}
