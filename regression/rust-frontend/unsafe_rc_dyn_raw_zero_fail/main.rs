// The `Weak` keeps the allocation, but no Rc is left.
use std::rc::Rc;

trait Value {
    fn get(&self) -> u64;
}
impl Value for u8 {
    fn get(&self) -> u64 {
        (*self).into()
    }
}
impl Value for u64 {
    fn get(&self) -> u64 {
        *self
    }
}

fn main() {
    let a: Rc<dyn Value> = Rc::new(3u8);
    let w = Rc::downgrade(&a);
    let p = Rc::into_raw(a);
    unsafe {
        Rc::decrement_strong_count(p);
        Rc::increment_strong_count(p);
    }
    assert!(w.upgrade().is_some());
}
