use std::cell::RefCell;
use std::rc::Rc;

fn main() {
    let a = Rc::new(RefCell::new(1u8));
    let b = Rc::clone(&a);
    *b.borrow_mut() = 5;
    assert!(*a.borrow() == 5);
}
