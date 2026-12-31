#![feature(box_vec_non_null)]
use std::ptr::NonNull;

fn main() {
    let x = esbmc::any_u32();
    let p: NonNull<u32> = Box::into_non_null(Box::new(x));
    let b = unsafe { Box::from_non_null(p) };
    assert!(*b != x);
}
