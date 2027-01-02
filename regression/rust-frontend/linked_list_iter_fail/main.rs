use std::collections::LinkedList;
fn main() {
    let x = esbmc::any_u8();
    let list = LinkedList::from([x, 2]);
    let mut last = 0;
    for v in list {
        last = v;
    }
    assert!(last == x);
}
