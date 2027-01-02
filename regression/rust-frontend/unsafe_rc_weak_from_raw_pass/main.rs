use std::rc::{Rc, Weak};

fn main() {
    let x = esbmc::any_i64();
    let a = Rc::new(x);
    let w = Rc::downgrade(&a);
    let p = Weak::into_raw(w);
    let w = unsafe { Weak::from_raw(p) };
    assert!(*w.upgrade().unwrap() == x);
    assert!(Rc::weak_count(&a) == 1);
    drop(w);
    assert!(Rc::weak_count(&a) == 0);
}
