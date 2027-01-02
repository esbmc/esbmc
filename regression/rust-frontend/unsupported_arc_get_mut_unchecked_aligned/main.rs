#![feature(get_mut_unchecked)]
// The counts before the value align the bytes of a `str` for a `u32` too.
use std::sync::Arc;

fn main() {
    let a: Arc<str> = Arc::from("abcd");
    let p = Arc::into_raw(a.clone()) as *const u32;
    let mut b = unsafe { Arc::from_raw(std::ptr::slice_from_raw_parts(p, 1)) };
    unsafe { Arc::get_mut_unchecked(&mut b)[0] = u32::MAX };
    assert!(a.len() == 4);
}
