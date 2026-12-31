#![feature(thin_box)]
use std::boxed::ThinBox;

fn main() {
    let x = esbmc::any_u8();
    let mut b = ThinBox::<[u8]>::new_unsize([1, x, 3]);
    b[0] = x;
    assert!(size_of_val(&b) == 8 && b.len() == 3 && b[1] == x);
    assert!(b[0] == x && b[2] == 3);
}
