#![feature(allocator_api)]
use std::alloc::Global;
use std::ptr::NonNull;

fn main() {
    let mut v = esbmc::any_u32();
    let p = NonNull::new(&raw mut v).unwrap();
    std::mem::forget(unsafe { Box::from_non_null_in(p, Global) });
}
