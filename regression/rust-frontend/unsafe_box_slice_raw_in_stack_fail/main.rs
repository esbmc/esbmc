#![feature(allocator_api)]
use std::alloc::Global;

fn main() {
    let mut x = [1u8, 2];
    let p: *mut [u8] = &mut x;
    drop(unsafe { Box::from_raw_in(p, Global) });
}
