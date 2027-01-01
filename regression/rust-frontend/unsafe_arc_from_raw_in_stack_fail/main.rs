#![feature(allocator_api)]
use std::alloc::Global;
use std::sync::Arc;

fn main() {
    let x = esbmc::any_u32();
    let a = unsafe { Arc::from_raw_in(&x, Global) };
    std::mem::forget(a);
}
