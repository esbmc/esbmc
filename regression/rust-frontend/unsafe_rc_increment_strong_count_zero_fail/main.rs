// A `Weak` keeps the allocation, but no `Rc` is left.
use std::rc::Rc;

fn main() {
    let a = Rc::new(esbmc::any_u32());
    let w = Rc::downgrade(&a);
    let p = Rc::as_ptr(&a);
    drop(a);
    unsafe { Rc::increment_strong_count(p) };
    assert!(w.weak_count() == 0);
}
