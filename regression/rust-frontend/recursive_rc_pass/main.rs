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
    let x = esbmc::any_u8();
    let leaf = node(1);
    let branch = node(x);
    *leaf.parent.borrow_mut() = Rc::downgrade(&branch);
    assert!(leaf.parent.borrow().upgrade().unwrap().value == x);
    drop(branch);
    assert!(leaf.parent.borrow().upgrade().is_none());
    assert!(leaf.value == 1);
}
