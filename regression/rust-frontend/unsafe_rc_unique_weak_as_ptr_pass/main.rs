#![feature(unique_rc_arc)]
use std::rc::UniqueRc;

fn main() {
    let x = esbmc::any_u32();
    let u = UniqueRc::new(x);
    let w = UniqueRc::downgrade(&u);
    let p = w.as_ptr();
    let y = unsafe { *p };
    drop(w);
    assert!(y == x && *u == x);
}
