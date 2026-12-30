use std::collections::VecDeque;
use std::rc::Rc;

fn main() {
    let a = Rc::new(esbmc::any_u8());
    let mut v = VecDeque::with_capacity(2);
    v.push_back(a.clone());
    v.push_front(a.clone());
    v.push_back(a.clone());
    assert!(Rc::strong_count(&a) == 4);
    v.truncate(2);
    assert!(Rc::strong_count(&a) == 3);
    assert!(v.pop_front().unwrap() == a);
    assert!(Rc::strong_count(&a) == 2);
    v.clear();
    assert!(Rc::strong_count(&a) == 1);
}
