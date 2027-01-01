#![feature(unique_rc_arc, allocator_api)]
use std::alloc::Global;
use std::rc::UniqueRc;

fn main() {
    let x = esbmc::any_u32();
    let u = UniqueRc::new_in(x, Global);
    assert!(*u != x);
    assert!(format!("{}", UniqueRc::new(4)) == "4");
}
