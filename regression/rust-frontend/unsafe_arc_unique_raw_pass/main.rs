#![feature(unique_rc_arc)]
use std::sync::{Arc, UniqueArc, Weak};

fn main() {
    let x = esbmc::any_u32();
    let u = UniqueArc::new(x);
    let p = UniqueArc::downgrade(&u).into_raw();
    let a = UniqueArc::into_arc(u);
    unsafe { Arc::increment_strong_count(p) };
    let b = unsafe { Arc::from_raw(p) };
    drop(unsafe { Weak::from_raw(p) });
    assert!(*b == x && Arc::strong_count(&a) == 2 && Arc::weak_count(&a) == 0);
}
