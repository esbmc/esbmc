#![feature(box_vec_non_null)]
use std::ptr::NonNull;

fn main() {
    let a = Box::into_raw(Box::new(esbmc::any_u32()));
    let p = NonNull::new(a).unwrap();
    drop(unsafe { Box::from_non_null(p) });
    std::mem::forget(unsafe { Box::from_non_null(p) });
}
