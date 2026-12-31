#![feature(allocator_api)]
use std::alloc::System;

fn main() {
    let b = Box::new_in(1, System);
    assert!(*b == 1);
}
