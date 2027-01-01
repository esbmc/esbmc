#![feature(unique_rc_arc, allocator_api)]
use std::alloc::Global;
use std::sync::UniqueArc;

fn main() {
    let x = esbmc::any_u32();
    let u = UniqueArc::new_in(x, Global);
    assert!(*u == x);
    assert!(format!("{}", UniqueArc::new(4)) == "4");
}
