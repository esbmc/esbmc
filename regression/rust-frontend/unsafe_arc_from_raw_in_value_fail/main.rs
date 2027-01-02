#![feature(allocator_api)]
use std::sync::Arc;

fn main() {
    let x = esbmc::any_u32();
    let (p, alloc) = Arc::into_raw_with_allocator(Arc::new(x));
    let a = unsafe { Arc::from_raw_in(p, alloc) };
    assert!(*a != x);
}
