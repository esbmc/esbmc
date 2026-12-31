#![feature(allocator_api)]
use std::alloc::Global;

// A box of a zero-sized value owns no memory.
fn main() {
    drop(Box::new_in((), Global));
    let b = Box::try_new_in([0u32; 0], Global).unwrap();
    assert!(b.len() == 0);
}
