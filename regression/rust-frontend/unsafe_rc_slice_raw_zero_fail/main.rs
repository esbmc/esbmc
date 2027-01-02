// The `Weak` keeps the allocation, but no Rc is left.
use std::rc::Rc;

fn main() {
    let a: Rc<[u8]> = Rc::from([1, 2].as_slice());
    let w = Rc::downgrade(&a);
    let p = Rc::into_raw(a);
    unsafe {
        Rc::decrement_strong_count(p);
        Rc::increment_strong_count(p);
    }
    assert!(w.upgrade().is_some());
}
