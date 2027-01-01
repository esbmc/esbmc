#![feature(unique_rc_arc)]
use std::rc::UniqueRc;

fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u8());
    let (a, b) = (UniqueRc::new(x), UniqueRc::from(y));
    assert!(a <= b || a == b);
}
