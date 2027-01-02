#![feature(allocator_api)]
use std::alloc::Global;
use std::rc::{Rc, Weak};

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
    let x = esbmc::any_u64();
    let a: Rc<dyn Value> = if x > 9 { Rc::new(x) } else { Rc::new(7u8) };
    let y = a.get();
    let (p, _) = Rc::into_raw_with_allocator(a);
    let a = unsafe {
        Rc::increment_strong_count_in(p, Global);
        Rc::from_raw_in(p, Global)
    };
    assert!(Rc::strong_count(&a) == 2);
    unsafe { Rc::decrement_strong_count_in(p, Global) };
    let (q, _) = Rc::downgrade(&a).into_raw_with_allocator();
    let w = unsafe { Weak::from_raw_in(q, Global) };
    assert!(Rc::strong_count(&a) == 1 && Rc::weak_count(&a) == 1);
    assert!(a.get() == y && w.upgrade().is_some());
}
