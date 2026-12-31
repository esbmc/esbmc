use std::rc::Rc;

fn main() {
    let x = esbmc::any_u32();
    let mut a = Rc::new(x);
    let weak = Rc::downgrade(&a);
    // Only a `Weak` is left: the value moves to a new allocation.
    *Rc::make_mut(&mut a) ^= 1;
    assert!(*a == x ^ 1);
    assert!(weak.upgrade().is_none());
}
