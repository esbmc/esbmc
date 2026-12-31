#![feature(allocator_api)]
use std::alloc::Global;

fn main() {
    let x = esbmc::any_u32();
    let (p, a) = Box::into_raw_with_allocator(Box::new_in(x, Global));
    let b = unsafe { Box::from_raw_in(p, a) };
    assert!(*b == x);
}
