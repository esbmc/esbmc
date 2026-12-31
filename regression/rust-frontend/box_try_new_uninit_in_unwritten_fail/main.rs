#![feature(allocator_api)]
use std::alloc::Global;

fn main() {
    let b = Box::<u32>::try_new_uninit_in(Global).unwrap();
    let _b = unsafe { b.assume_init() };
}
