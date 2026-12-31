#![feature(thin_box)]
use std::boxed::ThinBox;

#[repr(align(16))]
#[derive(Clone, Copy)]
struct Wide(u8);

fn main() {
    let x = esbmc::any_u8();
    let b = ThinBox::<[Wide]>::new_unsize([Wide(1), Wide(x)]);
    assert!(b.len() == 2 && b.as_ptr() as usize % 16 == 0);
    assert!(b[1].0 == 1);
}
