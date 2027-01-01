#![feature(allocator_api)]
use std::alloc::System;
use std::rc::Rc;

fn main() {
    let (p, alloc) = Rc::into_raw_with_allocator(Rc::new_in(1u8, System));
    let a = unsafe { Rc::from_raw_in(p, alloc) };
    assert!(*a == 1);
}
