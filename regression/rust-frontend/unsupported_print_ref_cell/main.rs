use std::cell::RefCell;
use std::rc::Rc;

#[derive(Debug)]
struct Node(RefCell<Option<Rc<Node>>>);
fn main() {
    let node = Rc::new(Node(RefCell::new(None)));
    *node.0.borrow_mut() = Some(node.clone());
    println!("{:?}", node);
}
