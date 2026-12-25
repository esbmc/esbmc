use std::collections::LinkedList;
fn main() {
    let mut list = LinkedList::from([esbmc::any_u8()]);
    list.pop_back();
    list.pop_front().unwrap();
}
