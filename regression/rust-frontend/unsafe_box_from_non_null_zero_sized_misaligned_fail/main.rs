#![feature(box_vec_non_null)]
use std::ptr::NonNull;

#[repr(align(8))]
struct Z;

fn main() {
    let p = NonNull::new(4usize as *mut Z).unwrap();
    std::mem::forget(unsafe { Box::from_non_null(p) });
}
