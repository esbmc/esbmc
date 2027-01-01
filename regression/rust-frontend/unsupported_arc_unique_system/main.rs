#![feature(unique_rc_arc, allocator_api)]
use std::alloc::System;
use std::sync::UniqueArc;

fn main() {
    let u = UniqueArc::new_in(esbmc::any_u32(), System);
    assert!(*u == *u);
}
