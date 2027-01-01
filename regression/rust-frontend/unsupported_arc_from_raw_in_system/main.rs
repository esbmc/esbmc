#![feature(allocator_api)]
use std::alloc::System;
use std::sync::Arc;

fn main() {
    let (p, alloc) = Arc::into_raw_with_allocator(Arc::new_in(1u8, System));
    let a = unsafe { Arc::from_raw_in(p, alloc) };
    assert!(*a == 1);
}
