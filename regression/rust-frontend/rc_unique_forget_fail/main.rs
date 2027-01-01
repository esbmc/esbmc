#![feature(unique_rc_arc)]
use std::rc::UniqueRc;

fn main() {
    let u = UniqueRc::new(esbmc::any_u32());
    std::mem::forget(u);
}
