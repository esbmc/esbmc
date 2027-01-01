#![feature(unique_rc_arc)]
use std::sync::{Arc, UniqueArc};

fn main() {
    let u = UniqueArc::new(esbmc::any_u32());
    let w = UniqueArc::downgrade(&u);
    unsafe { Arc::increment_strong_count(w.as_ptr()) };
}
