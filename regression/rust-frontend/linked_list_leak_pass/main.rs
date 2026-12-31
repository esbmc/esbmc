use std::collections::LinkedList;
use std::rc::Rc;
fn main() {
    let rc = Rc::new(esbmc::any_u8());
    let mut list = LinkedList::new();
    list.push_back(rc.clone());
    list.push_back(rc.clone());
    list.push_back(rc.clone());
    list.pop_front();
    assert!(Rc::strong_count(&rc) == 3);
    list.clear();
    assert!(Rc::strong_count(&rc) == 1);
    list.push_back(rc);
}
