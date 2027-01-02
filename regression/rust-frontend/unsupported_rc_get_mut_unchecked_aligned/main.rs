#![feature(get_mut_unchecked)]
// The counts before the value align the bytes of a `str` for a `u32` too.
use std::rc::Rc;

fn main() {
    let a: Rc<str> = Rc::from("abcd");
    let p = Rc::into_raw(a.clone()) as *const u32;
    let mut b = unsafe { Rc::from_raw(std::ptr::slice_from_raw_parts(p, 1)) };
    unsafe { Rc::get_mut_unchecked(&mut b)[0] = u32::MAX };
    assert!(a.len() == 4);
}
