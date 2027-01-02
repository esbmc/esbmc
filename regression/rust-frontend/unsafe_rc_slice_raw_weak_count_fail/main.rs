// `from_raw` takes over the count that `into_raw` left.
use std::rc::{Rc, Weak};

fn main() {
    let a: Rc<[u16]> = Rc::from([esbmc::any_u16()].as_slice());
    let w = unsafe { Weak::from_raw(Weak::into_raw(Rc::downgrade(&a))) };
    drop(w);
    assert!(Rc::weak_count(&a) == 1);
}
