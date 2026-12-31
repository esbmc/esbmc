#![feature(allocator_api)]
use std::alloc::Global;

fn main() {
    let a = Box::into_raw(Box::new(esbmc::any_u32()));
    let p = a;
    drop(unsafe { Box::from_raw_in(p, Global) });
    std::mem::forget(unsafe { Box::from_raw_in(p, Global) });
}
