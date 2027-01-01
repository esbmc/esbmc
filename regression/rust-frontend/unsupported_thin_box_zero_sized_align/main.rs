#![feature(thin_box)]
use std::boxed::ThinBox;

#[repr(align(16))]
struct Wide;

fn main() {
    let b = ThinBox::<[Wide]>::new_unsize([Wide]);
    assert!(b.as_ptr() as usize % 16 == 0);
}
