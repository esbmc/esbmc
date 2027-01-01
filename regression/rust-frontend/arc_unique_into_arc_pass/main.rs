#![feature(unique_rc_arc)]
use std::sync::{Arc, UniqueArc};

fn main() {
    let x = esbmc::any_u32();
    let mut u = UniqueArc::new(0);
    let w = UniqueArc::downgrade(&u);
    *u = x;
    assert!(w.upgrade().is_none());
    let a = UniqueArc::into_arc(u);
    assert!(Arc::strong_count(&a) == 1 && Arc::weak_count(&a) == 1);
    assert!(*w.upgrade().unwrap() == x);
}
