use std::rc::{Rc, Weak};

fn main() {
    let a = Rc::new(esbmc::any_i64());
    let p = Weak::into_raw(Rc::downgrade(&a));
    let w = unsafe { Weak::from_raw(p) };
    drop(w);
    assert!(Rc::weak_count(&a) == 1);
}
