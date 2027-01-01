#![feature(allocator_api)]
use std::alloc::Global;
use std::rc::{Rc, Weak};

fn main() {
    let x = esbmc::any_u32();
    let a = Rc::new(x);
    let (p, alloc) = Rc::downgrade(&a).into_raw_with_allocator();
    let w = unsafe { Weak::from_raw_in(p, alloc) };
    assert!(*w.upgrade().unwrap() == x && Rc::weak_count(&a) == 1);
    drop(a);
    let (p, _) = w.into_raw_with_allocator();
    assert!(unsafe { Weak::from_raw_in(p, Global) }.upgrade().is_none());
    let (p, _) = Weak::<u32>::new_in(Global).into_raw_with_allocator();
    assert!(unsafe { Weak::from_raw_in(p, Global) }.upgrade().is_none());
}
