#![feature(unique_rc_arc)]
use std::rc::UniqueRc;

fn main() {
    let u = UniqueRc::new(esbmc::any_u32());
    let p: *const u32 = &*u;
    drop(u);
    let _x = unsafe { *p };
}
