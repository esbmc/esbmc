use std::collections::VecDeque;
use std::rc::Rc;

// Each element is dropped once, also after the buffer has moved.
fn main() {
    let a = Rc::new(1u8);
    let mut v = VecDeque::with_capacity(2);
    v.push_back(a.clone());
    v.push_front(a.clone());
    v.push_back(a.clone());
    assert!(Rc::strong_count(&a) == 4);
    v.clear();
    assert!(Rc::strong_count(&a) != 1);
}
