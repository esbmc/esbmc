#![feature(allocator_api)]
use std::alloc::{Allocator, Global, Layout};

// Undefined behaviour: the layout is not that of the allocation.
fn main() {
    let p = Global.allocate(Layout::new::<u32>()).unwrap();
    unsafe { Global.deallocate(p.cast(), Layout::new::<u64>()) };
}
