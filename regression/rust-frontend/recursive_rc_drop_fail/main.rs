use std::cell::RefCell;
use std::rc::{Rc, Weak};

struct Node {
    value: u8,
    parent: RefCell<Weak<Node>>,
}

fn node(value: u8) -> Rc<Node> {
    Rc::new(Node { value, parent: RefCell::new(Weak::new()) })
}

fn main() {
    let leaf = node(1);
    let branch = node(esbmc::any_u8());
    *leaf.parent.borrow_mut() = Rc::downgrade(&branch);
    drop(branch);
    assert!(leaf.parent.borrow().upgrade().is_some());
    assert!(leaf.value == 1);
}
