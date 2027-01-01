#![feature(unique_rc_arc)]
use std::sync::{Arc, UniqueArc};

fn main() {
    let u = UniqueArc::new(esbmc::any_u32());
    let w = UniqueArc::downgrade(&u);
    drop(unsafe { Arc::from_raw(w.as_ptr()) });
}
