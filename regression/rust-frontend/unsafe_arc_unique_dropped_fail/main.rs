#![feature(unique_rc_arc)]
use std::sync::UniqueArc;

fn main() {
    let u = UniqueArc::new(esbmc::any_u32());
    let p: *const u32 = &*u;
    drop(u);
    let _x = unsafe { *p };
}
