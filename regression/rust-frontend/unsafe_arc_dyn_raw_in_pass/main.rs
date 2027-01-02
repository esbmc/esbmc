#![feature(allocator_api)]
use std::alloc::Global;
use std::sync::{Arc, Weak};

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
    let a: Arc<dyn Value> = if x > 9 { Arc::new(x) } else { Arc::new(7u8) };
    let y = a.get();
    let (p, _) = Arc::into_raw_with_allocator(a);
    let a = unsafe {
        Arc::increment_strong_count_in(p, Global);
        Arc::from_raw_in(p, Global)
    };
    assert!(Arc::strong_count(&a) == 2);
    unsafe { Arc::decrement_strong_count_in(p, Global) };
    let (q, _) = Arc::downgrade(&a).into_raw_with_allocator();
    let w = unsafe { Weak::from_raw_in(q, Global) };
    assert!(Arc::strong_count(&a) == 1 && Arc::weak_count(&a) == 1);
    assert!(a.get() == y && w.upgrade().is_some());
}
