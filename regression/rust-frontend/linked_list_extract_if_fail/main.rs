use std::collections::LinkedList;
fn main() {
    let x = esbmc::any_u8();
    let mut list = LinkedList::from([x]);
    assert!(list.extract_if(|v| *v == 9).next().is_none());
}
