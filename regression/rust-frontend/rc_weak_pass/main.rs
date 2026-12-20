use std::rc::Rc;

fn main() {
    let x = esbmc::any_u8();
    let a = Rc::new(x);
    let w = Rc::downgrade(&a);
    assert!(*w.upgrade().unwrap() == x);
    assert!(Rc::strong_count(&a) == 1 && Rc::weak_count(&a) == 1);
    drop(a);
    assert!(w.upgrade().is_none());
}
