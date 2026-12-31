#![feature(allocator_api)]
#![feature(thin_box)]
use std::boxed::ThinBox;

fn main() {
    let x = esbmc::any_u32();
    let mut a = ThinBox::new(x);
    *a = x.wrapping_add(1);
    let b = ThinBox::try_new(*a).unwrap();
    let c = ThinBox::from(*b);
    assert!(*c == x.wrapping_add(1));
}
