#![feature(unique_rc_arc)]
use std::sync::UniqueArc;

fn main() {
    let u = UniqueArc::new(esbmc::any_u8());
    assert!(format!("{:p}", u).len() > 2);
}
