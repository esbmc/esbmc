#![feature(allocator_api)]
use std::alloc::Global;
use std::sync::Arc;

fn main() {
    let (p, alloc) = Arc::into_raw_with_allocator(Arc::new(esbmc::any_u8()));
    drop(unsafe { Arc::from_raw_in(p, alloc) });
    let a = unsafe { Arc::from_raw_in(p, Global) };
    std::mem::forget(a);
}
