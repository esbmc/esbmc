#![feature(unique_rc_arc)]
use std::sync::UniqueArc;

fn main() {
    let x = esbmc::any_u32();
    let u = UniqueArc::new(x);
    let w = UniqueArc::downgrade(&u);
    assert!(w.upgrade().is_none() && *u == x);
    drop(u);
    assert!(w.upgrade().is_none());
}
