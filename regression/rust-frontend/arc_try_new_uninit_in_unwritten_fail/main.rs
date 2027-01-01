#![feature(allocator_api)]
use std::alloc::Global;
use std::sync::Arc;

fn main() {
    let a = Arc::<u32>::try_new_uninit_in(Global).unwrap();
    let a = unsafe { a.assume_init() };
    assert!(Arc::strong_count(&a) == 1);
}
