#![feature(get_mut_unchecked)]
// The `str` is reached through a `Weak` only.
use std::sync::{Arc, Weak};

fn main() {
    let mut a: Arc<[u8]> = Arc::from([97, 98].as_slice());
    let w = Weak::into_raw(Arc::downgrade(&a)) as *const str;
    let w: Weak<str> = unsafe { Weak::from_raw(w) };
    unsafe { Arc::get_mut_unchecked(&mut a)[0] = 0xff };
    let s: &str = unsafe { &*w.as_ptr() };
    assert!(s.len() == 2);
}
