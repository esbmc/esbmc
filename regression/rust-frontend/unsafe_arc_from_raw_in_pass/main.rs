#![feature(allocator_api)]
use std::alloc::Global;
use std::sync::Arc;

fn main() {
    let x = esbmc::any_u32();
    let a = Arc::new_in(x, Global);
    let b = Arc::clone(&a);
    let (p, alloc) = Arc::into_raw_with_allocator(a);
    let a = unsafe { Arc::from_raw_in(p, alloc) };
    assert!(*a == x && Arc::ptr_eq(&a, &b) && Arc::strong_count(&a) == 2);
}
