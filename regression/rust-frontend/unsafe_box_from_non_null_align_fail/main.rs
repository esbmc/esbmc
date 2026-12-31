#![feature(box_vec_non_null)]
use std::alloc::{alloc, Layout};
use std::ptr::NonNull;

fn main() {
    let a = unsafe { alloc(Layout::from_size_align(8, 16).unwrap()) } as *mut u64;
    unsafe { a.write(9) };
    let p = NonNull::new(a).unwrap();
    std::mem::forget(unsafe { Box::from_non_null(p) });
}
