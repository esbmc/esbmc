#![feature(unique_rc_arc)]
use std::rc::UniqueRc;

fn main() {
    let u = UniqueRc::new(Some(4));
    assert!(format!("{:?}", u) == "Some(4)");
}
