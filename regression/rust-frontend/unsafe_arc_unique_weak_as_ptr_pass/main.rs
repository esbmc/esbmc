#![feature(unique_rc_arc)]
use std::sync::UniqueArc;

fn main() {
    let x = esbmc::any_u32();
    let u = UniqueArc::new(x);
    let w = UniqueArc::downgrade(&u);
    let p = w.as_ptr();
    let y = unsafe { *p };
    drop(w);
    assert!(y == x && *u == x);
}
