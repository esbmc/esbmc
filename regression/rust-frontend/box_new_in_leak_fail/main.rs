#![feature(allocator_api)]
use std::alloc::Global;

fn main() {
    std::mem::forget(Box::new_in(esbmc::any_u32(), Global));
}
