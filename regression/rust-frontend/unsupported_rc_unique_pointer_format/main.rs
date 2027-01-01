#![feature(unique_rc_arc)]
use std::rc::UniqueRc;

fn main() {
    let u = UniqueRc::new(esbmc::any_u8());
    assert!(format!("{:p}", u).len() > 2);
}
