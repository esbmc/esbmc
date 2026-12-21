use std::cell::RefCell;
use std::sync::Arc;

fn main() {
    let a = Arc::new(RefCell::new(1u8));
    let b = Arc::clone(&a);
    *b.borrow_mut() = 5;
    assert!(*a.borrow() == 5);
}
