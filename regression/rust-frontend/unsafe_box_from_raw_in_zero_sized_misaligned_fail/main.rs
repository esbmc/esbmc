#![feature(allocator_api)]
use std::alloc::Global;

#[repr(align(8))]
struct Z;

fn main() {
    let p = 4usize as *mut Z;
    std::mem::forget(unsafe { Box::from_raw_in(p, Global) });
}
