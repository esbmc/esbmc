#![feature(unique_rc_arc, allocator_api)]
use std::alloc::System;
use std::rc::UniqueRc;

fn main() {
    let u = UniqueRc::new_in(esbmc::any_u32(), System);
    assert!(*u == *u);
}
