#![allow(dead_code)]
use std::rc::Rc;

#[derive(Debug)]
enum List {
    Nil,
    Cons(Box<List>),
}
fn main() {
    let list = List::Cons(Box::new(List::Cons(Box::new(List::Nil))));
    assert!(format!("{list:?}") == "Cons(Cons(Nil))");
    let s = format!("{:?}", Rc::new(Some(4)));
    assert!(s == "Rc(Some(4))");
}
