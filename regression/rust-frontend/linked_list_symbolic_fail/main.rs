use std::collections::LinkedList;
fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n < 4);
    let mut list = LinkedList::new();
    let mut i = 0;
    while i < n {
        list.push_back(i);
        i += 1;
    }
    assert!(list.back() != Some(&2));
}
