#![feature(allocator_api)]
use std::alloc::Global;
use std::sync::Arc;

fn main() {
    let x = esbmc::any_u32();
    unsafe { Arc::increment_strong_count_in(&x, Global) };
}
