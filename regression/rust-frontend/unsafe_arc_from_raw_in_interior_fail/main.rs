#![feature(allocator_api)]
use std::alloc::Global;
use std::sync::Arc;

fn main() {
    let r: Arc<[u32; 16]> = Arc::new([1; 16]);
    let p: *const u32 = &r[4];
    let a = unsafe { Arc::from_raw_in(p, Global) };
    std::mem::forget(a);
}
