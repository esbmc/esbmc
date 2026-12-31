#![feature(thin_box)]
use std::mem::MaybeUninit;
use std::boxed::ThinBox;

fn main() {
    let b = ThinBox::<[MaybeUninit<u8>]>::new_unsize([MaybeUninit::<u8>::uninit(); 2]);
    let _v = unsafe { b[1].assume_init() };
}
