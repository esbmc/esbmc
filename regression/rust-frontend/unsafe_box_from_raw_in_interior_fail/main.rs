#![feature(allocator_api)]
use std::alloc::Global;

fn main() {
    let a = Box::into_raw(Box::new([esbmc::any_u32(), 1])) as *mut u32;
    let p = unsafe { a.add(1) };
    std::mem::forget(unsafe { Box::from_raw_in(p, Global) });
}
