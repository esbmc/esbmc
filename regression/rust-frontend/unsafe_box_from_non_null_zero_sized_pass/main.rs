#![feature(box_vec_non_null)]
use std::ptr::NonNull;

#[repr(align(8))]
struct Z;

fn main() {
    drop(unsafe { Box::from_non_null(NonNull::<Z>::dangling()) });
    let p = Box::into_non_null(Box::new(Z));
    drop(unsafe { Box::from_non_null(p) });
}
