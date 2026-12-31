// Boxes and reference-counted allocations are objects of their own.
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::Arc;

struct Node {
    id: u8,
    next: Option<Box<Node>>,
}

fn main() {
    let v = esbmc::any_u8();
    let a = Rc::new(v);
    let b = Rc::new(v);
    let c = a.clone();
    assert!(Rc::ptr_eq(&a, &c));
    assert!(!Rc::ptr_eq(&a, &b));
    let (d, e) = (Arc::new(v), Arc::new(v));
    assert!(!Arc::ptr_eq(&d, &e));
    assert!(NonNull::from(&*a) != NonNull::from(&*b));
    let list = Node {
        id: v,
        next: Some(Box::new(Node { id: v, next: None })),
    };
    let tail: &Node = list.next.as_ref().unwrap();
    assert!(tail.id == list.id);
    assert!(!std::ptr::eq(tail, &list));
}
