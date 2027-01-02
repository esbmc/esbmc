#![feature(allocator_api)]
use std::alloc::Global;
use std::sync::Arc;

fn main() {
    let a = Arc::new(esbmc::any_i64());
    unsafe { Arc::increment_strong_count_in(Arc::as_ptr(&a), Global) };
    assert!(Arc::strong_count(&a) == 1);
}
