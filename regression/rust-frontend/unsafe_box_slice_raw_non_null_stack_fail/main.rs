#![feature(box_vec_non_null)]
use std::ptr::NonNull;

fn main() {
    let mut x = [1u8, 2];
    let p: NonNull<[u8]> = NonNull::from(&mut x[..]);
    drop(unsafe { Box::from_non_null(p) });
}
