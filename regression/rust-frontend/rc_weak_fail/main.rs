use std::rc::Rc;

fn main() {
    let a = Rc::new(esbmc::any_u8());
    let w = Rc::downgrade(&a);
    drop(a);
    assert!(w.upgrade().is_some());
}
