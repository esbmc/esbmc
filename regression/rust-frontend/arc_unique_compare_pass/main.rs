#![feature(unique_rc_arc)]
use std::sync::UniqueArc;

fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u8());
    let (a, b) = (UniqueArc::new(x), UniqueArc::from(y));
    assert!((a == b) == (x == y) && (a < b) == (x < y));
    assert!(a.cmp(&b) == x.cmp(&y));
}
