#![feature(unique_rc_arc)]
use std::rc::{Rc, UniqueRc};

fn main() {
    let u = UniqueRc::new(esbmc::any_u32());
    let w = UniqueRc::downgrade(&u);
    drop(unsafe { Rc::from_raw(w.as_ptr()) });
}
