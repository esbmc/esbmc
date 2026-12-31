#![feature(allocator_api)]
use std::alloc::Global;

fn main() {
    let mut v = esbmc::any_u32();
    let p = &raw mut v;
    std::mem::forget(unsafe { Box::from_raw_in(p, Global) });
}
