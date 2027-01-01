#![feature(thin_box)]
use std::boxed::ThinBox;

fn main() {
    let a = ThinBox::new(esbmc::any_u32());
    let _b = unsafe { std::ptr::read(&a) };
}
