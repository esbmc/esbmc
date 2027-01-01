#![feature(unique_rc_arc)]
use std::sync::{Arc, UniqueArc};

fn main() {
    let x = esbmc::any_u16();
    let mut u: UniqueArc<[u16]> = UniqueArc::new([1, 2, 3]);
    u[2] = x;
    let w = UniqueArc::downgrade(&u);
    let a: Arc<[u16]> = UniqueArc::into_arc(u);
    assert!(a.len() == 3 && w.upgrade().unwrap()[2] != x);
}
