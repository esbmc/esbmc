#![feature(allocator_api)]
use std::alloc::Global;
use std::rc::Rc;

fn main() {
    let x = esbmc::any_u32();
    unsafe { Rc::increment_strong_count_in(&x, Global) };
}
