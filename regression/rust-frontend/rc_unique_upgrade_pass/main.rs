#![feature(unique_rc_arc)]
use std::rc::UniqueRc;

fn main() {
    let x = esbmc::any_u32();
    let u = UniqueRc::new(x);
    let w = UniqueRc::downgrade(&u);
    assert!(w.upgrade().is_none() && *u == x);
    drop(u);
    assert!(w.upgrade().is_none());
}
