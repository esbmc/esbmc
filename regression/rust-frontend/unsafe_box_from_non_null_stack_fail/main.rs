#![feature(box_vec_non_null)]
use std::ptr::NonNull;

fn main() {
    let mut v = esbmc::any_u32();
    let p = NonNull::new(&raw mut v).unwrap();
    std::mem::forget(unsafe { Box::from_non_null(p) });
}
