#![feature(allocator_api)]
use std::alloc::Global;
use std::sync::Arc;

fn main() {
    let a: Arc<u32> = unsafe { Arc::from_raw_in(std::ptr::null(), Global) };
    std::mem::forget(a);
}
