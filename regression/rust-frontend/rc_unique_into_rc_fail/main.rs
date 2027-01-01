#![feature(unique_rc_arc)]
use std::rc::{Rc, UniqueRc};

fn main() {
    let x = esbmc::any_u32();
    let mut u = UniqueRc::new(0);
    let w = UniqueRc::downgrade(&u);
    *u = x;
    assert!(w.upgrade().is_none());
    let a = UniqueRc::into_rc(u);
    assert!(Rc::strong_count(&a) == 1 && Rc::weak_count(&a) == 1);
    assert!(*w.upgrade().unwrap() != x);
}
