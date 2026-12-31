#![feature(allocator_api)]
use std::alloc::Global;

fn main() {
    let x = esbmc::any_u32();
    let mut v = Vec::with_capacity_in(1, Global);
    v.push(x);
    v.push(3);
    assert!(v[0] == x && v.len() == 2);
}
