#![feature(allocator_api, box_vec_non_null)]
use std::ptr::NonNull;

fn main() {
    let b: Box<[u32]> = Box::new([1, 2]);
    let (p, a) = Box::into_non_null_with_allocator(b);
    let p = NonNull::slice_from_raw_parts(p.cast::<u32>(), 3);
    drop(unsafe { Box::from_non_null_in(p, a) });
}
