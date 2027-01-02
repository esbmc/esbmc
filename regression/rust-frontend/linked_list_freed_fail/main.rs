use std::collections::LinkedList;
fn main() {
    let mut list = LinkedList::from([esbmc::any_u8()]);
    let p = &raw const *list.front().unwrap();
    list.pop_front();
    let v = unsafe { *p };
    assert!(v == v);
}
