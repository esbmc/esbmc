#![feature(get_mut_unchecked)]
// The `str` is reached through a `Weak` only.
use std::rc::{Rc, Weak};

fn main() {
    let mut a: Rc<[u8]> = Rc::from([97, 98].as_slice());
    let w = Weak::into_raw(Rc::downgrade(&a)) as *const str;
    let w: Weak<str> = unsafe { Weak::from_raw(w) };
    unsafe { Rc::get_mut_unchecked(&mut a)[0] = 0xff };
    let s: &str = unsafe { &*w.as_ptr() };
    assert!(s.len() == 2);
}
