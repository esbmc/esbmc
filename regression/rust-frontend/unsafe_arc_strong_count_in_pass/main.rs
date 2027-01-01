#![feature(allocator_api)]
use std::alloc::Global;
use std::sync::Arc;

fn main() {
    let x = esbmc::any_i64();
    let (p, alloc) = Arc::into_raw_with_allocator(Arc::new(x));
    unsafe { Arc::increment_strong_count_in(p, Global) };
    let a = unsafe { Arc::from_raw_in(p, alloc) };
    assert!(Arc::strong_count(&a) == 2);
    unsafe { Arc::decrement_strong_count_in(p, Global) };
    assert!(Arc::strong_count(&a) == 1 && *a == x);
}
