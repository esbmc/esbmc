#![feature(allocator_api)]
use std::alloc::Global;
use std::sync::{Arc, Weak};

fn main() {
    let a = Arc::new(esbmc::any_i64());
    let p = Weak::into_raw(Arc::downgrade(&a));
    drop(unsafe { Weak::from_raw_in(p, Global) });
    assert!(Arc::weak_count(&a) == 1);
}
