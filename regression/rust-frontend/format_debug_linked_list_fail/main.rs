use std::collections::LinkedList;

fn main() {
    let list = LinkedList::from([1u8, 2]);
    let s = format!("{list:?}");
    assert!(s == "[2, 1]");
}
