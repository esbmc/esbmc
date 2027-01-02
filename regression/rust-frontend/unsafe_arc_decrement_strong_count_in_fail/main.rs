#![feature(allocator_api)]
use std::alloc::Global;
use std::sync::Arc;

fn main() {
    let a = Arc::new(esbmc::any_i64());
    let p = Arc::into_raw(a.clone());
    unsafe { Arc::decrement_strong_count_in(p, Global) };
    assert!(Arc::strong_count(&a) == 2);
}
