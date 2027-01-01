#![feature(thin_box)]
use std::boxed::ThinBox;

fn main() {
    let mut a = ThinBox::<[u8]>::new_unsize([esbmc::any_u8(); 2]);
    let p = &raw mut a[1];
    drop(a);
    let _v = unsafe { *p };
}
