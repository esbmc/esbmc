use std::cell::RefCell;
use std::rc::Rc;

#[derive(Debug)]
struct Node(RefCell<Option<Rc<Node>>>);
fn main() {
    let node = Rc::new(Node(RefCell::new(None)));
    println!("{:?}", node);
    let mut next = node.0.borrow_mut();
    *next = Some(node.clone());
    println!("{:?}", node);
    *next = None;
    drop(next);
    assert!(Rc::strong_count(&node) == 1);
}
