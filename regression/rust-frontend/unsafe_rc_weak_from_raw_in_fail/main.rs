#![feature(allocator_api)]
use std::alloc::Global;
use std::rc::{Rc, Weak};

fn main() {
    let a = Rc::new(esbmc::any_i64());
    let p = Weak::into_raw(Rc::downgrade(&a));
    drop(unsafe { Weak::from_raw_in(p, Global) });
    assert!(Rc::weak_count(&a) == 1);
}
