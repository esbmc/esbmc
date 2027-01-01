#![feature(unique_rc_arc)]
use std::rc::{Rc, UniqueRc, Weak};

fn main() {
    let x = esbmc::any_u32();
    let u = UniqueRc::new(x);
    let p = UniqueRc::downgrade(&u).into_raw();
    let a = UniqueRc::into_rc(u);
    unsafe { Rc::increment_strong_count(p) };
    let b = unsafe { Rc::from_raw(p) };
    drop(unsafe { Weak::from_raw(p) });
    assert!(*b == x && Rc::strong_count(&a) == 2 && Rc::weak_count(&a) == 0);
}
