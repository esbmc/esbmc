#![feature(thin_box)]
use std::boxed::ThinBox;

fn main() {
    let i = esbmc::any_usize();
    let b = ThinBox::<[u32]>::new_unsize([1, 2, 3]);
    esbmc::assume(i <= 3);
    assert!(b[i] > 0); // out of bounds
}
