use std::collections::LinkedList;
fn main() {
    let mut units = LinkedList::from([(), ()]);
    if esbmc::any_bool() {
        units.pop_back();
    }
    assert!(units.len() == 2);
}
