use std::collections::LinkedList;
fn main() {
    let at = esbmc::any_bool() as usize + 1;
    let mut list = LinkedList::from([1u8]);
    list.split_off(at);
}
