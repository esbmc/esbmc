use std::collections::LinkedList;
fn leak(x: u8) {
    let mut list = LinkedList::from([1, x]);
    list.pop_front();
    std::mem::forget(list);
}
fn main() {
    leak(esbmc::any_u8());
}
