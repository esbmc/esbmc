#![feature(thin_box)]
use std::boxed::ThinBox;

fn main() {
    std::mem::forget(ThinBox::<[u8]>::new_unsize([esbmc::any_u8(); 3]));
}
