#![feature(unique_rc_arc)]
use std::mem::MaybeUninit;
use std::rc::UniqueRc;

fn main() {
    let u = UniqueRc::new(MaybeUninit::<u32>::uninit());
    let _x = unsafe { u.assume_init() };
}
