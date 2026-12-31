use std::rc::Rc;

fn main() {
    let mut a = Rc::new(Box::new(3u8));
    let b = Rc::clone(&a);
    **Rc::make_mut(&mut a) = 4;
    assert!(**a == 4 && **b == 3);
    let weak = Rc::downgrade(&a);
    **Rc::make_mut(&mut a) = 5;
    assert!(**a == 5 && weak.upgrade().is_none());
}
