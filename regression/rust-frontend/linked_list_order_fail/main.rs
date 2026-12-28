use std::collections::LinkedList;
fn main() {
    let x = esbmc::any_u8();
    let mut list = LinkedList::new();
    list.push_back(x);
    list.push_front(1);
    assert!(list.pop_front() == Some(x));
}
