#![feature(allocator_api)]
use std::alloc::Global;

enum Void {}

fn main() {
    let mut x = 0u8;
    let p = &raw mut x as *mut Void;
    std::mem::forget(unsafe { Box::from_raw_in(p, Global) });
}
