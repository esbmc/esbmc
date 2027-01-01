// An `i32` is not a `u32`, although every bit pattern is valid for both.
#![feature(downcast_unchecked)]
use std::any::Any;

fn main() {
    let mut x = esbmc::any_i32();
    let any: &mut dyn Any = &mut x;
    unsafe { *any.downcast_unchecked_mut::<u32>() = 1 };
    assert!(x == 1);
}
