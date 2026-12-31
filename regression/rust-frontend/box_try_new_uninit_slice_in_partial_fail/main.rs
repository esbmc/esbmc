#![feature(allocator_api)]
use std::alloc::Global;

fn main() {
    let mut b = Box::<[u32]>::try_new_uninit_slice_in(2, Global).unwrap();
    b[1].write(esbmc::any_u32());
    let _b = unsafe { b.assume_init() };
}
