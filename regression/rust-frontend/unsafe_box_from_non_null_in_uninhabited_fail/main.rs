#![feature(allocator_api)]
use std::alloc::Global;
use std::ptr::NonNull;

enum Void {}

fn main() {
    let mut x = 0u8;
    let p = NonNull::new(&raw mut x as *mut Void).unwrap();
    std::mem::forget(unsafe { Box::from_non_null_in(p, Global) });
}
