#![feature(unique_rc_arc)]
use std::rc::{Rc, UniqueRc};

fn main() {
    let u = UniqueRc::new(esbmc::any_u32());
    let w = UniqueRc::downgrade(&u);
    unsafe { Rc::increment_strong_count(w.as_ptr()) };
}
