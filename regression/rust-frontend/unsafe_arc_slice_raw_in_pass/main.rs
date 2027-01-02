#![feature(allocator_api)]
use std::sync::Arc;

fn main() {
    let a: Arc<[u8]> = Arc::new([1, 2]);
    let (p, alloc) = Arc::into_raw_with_allocator(a);
    let a = unsafe { Arc::from_raw_in(p, alloc) };
    assert!(a.len() == 2);
}
