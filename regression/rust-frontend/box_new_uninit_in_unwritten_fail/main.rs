#![feature(allocator_api)]
use std::alloc::Global;

fn main() {
    let b = Box::<u32>::new_uninit_in(Global);
    let _b = unsafe { b.assume_init() };
}
