#![feature(unique_rc_arc)]
use std::rc::{Rc, UniqueRc};

fn main() {
    let x = esbmc::any_u16();
    let mut u: UniqueRc<[u16]> = UniqueRc::new([1, 2, 3]);
    u[2] = x;
    let w = UniqueRc::downgrade(&u);
    let a: Rc<[u16]> = UniqueRc::into_rc(u);
    assert!(a.len() == 3 && w.upgrade().unwrap()[2] != x);
}
