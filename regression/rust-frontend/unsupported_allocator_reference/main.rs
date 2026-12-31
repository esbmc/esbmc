#![feature(allocator_api)]
use std::alloc::Global;

fn main() {
    let b = Box::new_in(1, &Global);
    assert!(*b == 1);
}
