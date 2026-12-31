#![feature(allocator_api)]
use std::alloc::Global;
use std::ptr::NonNull;

fn main() {
    let a = Box::into_raw(Box::new(esbmc::any_u32()));
    let p = NonNull::new(a).unwrap();
    drop(unsafe { Box::from_non_null_in(p, Global) });
    std::mem::forget(unsafe { Box::from_non_null_in(p, Global) });
}
