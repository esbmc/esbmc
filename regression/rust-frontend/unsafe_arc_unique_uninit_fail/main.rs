#![feature(unique_rc_arc)]
use std::mem::MaybeUninit;
use std::sync::UniqueArc;

fn main() {
    let u = UniqueArc::new(MaybeUninit::<u32>::uninit());
    let _x = unsafe { u.assume_init() };
}
