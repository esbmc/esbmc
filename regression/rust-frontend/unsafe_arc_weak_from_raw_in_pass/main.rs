#![feature(allocator_api)]
use std::alloc::Global;
use std::sync::{Arc, Weak};

fn main() {
    let x = esbmc::any_u32();
    let a = Arc::new(x);
    let (p, alloc) = Arc::downgrade(&a).into_raw_with_allocator();
    let w = unsafe { Weak::from_raw_in(p, alloc) };
    assert!(*w.upgrade().unwrap() == x && Arc::weak_count(&a) == 1);
    drop(a);
    let (p, _) = w.into_raw_with_allocator();
    assert!(unsafe { Weak::from_raw_in(p, Global) }.upgrade().is_none());
    let (p, _) = Weak::<u32>::new_in(Global).into_raw_with_allocator();
    assert!(unsafe { Weak::from_raw_in(p, Global) }.upgrade().is_none());
}
