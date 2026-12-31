#![feature(allocator_api)]
use std::alloc::{alloc, Global, Layout};

fn main() {
    let a = unsafe { alloc(Layout::from_size_align(8, 16).unwrap()) } as *mut u64;
    unsafe { a.write(9) };
    let p = a;
    std::mem::forget(unsafe { Box::from_raw_in(p, Global) });
}
