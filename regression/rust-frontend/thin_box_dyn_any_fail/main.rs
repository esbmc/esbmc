#![feature(thin_box)]
use std::any::Any;
use std::boxed::ThinBox;

fn main() {
    let x = esbmc::any_i32();
    let mut b: ThinBox<dyn Any> = ThinBox::new_unsize(x);
    *b.downcast_mut::<i32>().unwrap() ^= 1;
    assert!(b.is::<u32>());
}
