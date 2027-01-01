#![feature(allocator_api)]
use std::alloc::Global;
use std::sync::Arc;

fn main() {
    let x = esbmc::any_u32();
    let a = Arc::try_new_in(x, Global).unwrap();
    assert!(*a != x);
}
