#![feature(allocator_api)]
use std::alloc::Global;

fn main() {
    let a = unsafe { Box::<u32>::try_new_zeroed().unwrap().assume_init() };
    let b = unsafe { Box::<u32>::try_new_zeroed_in(Global).unwrap().assume_init() };
    let c = unsafe { Box::<u32>::new_zeroed_in(Global).assume_init() };
    assert!(*a == 0 && *b == 0 && *c == 0);
}
