#![feature(unique_rc_arc)]
use std::sync::UniqueArc;

fn main() {
    let u = UniqueArc::new(Some(4));
    assert!(format!("{:?}", u) == "Some(4)");
}
