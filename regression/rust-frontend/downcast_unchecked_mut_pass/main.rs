#![feature(downcast_unchecked)]
use std::any::Any;

fn main() {
    let mut x = esbmc::any_u32();
    let before = x;
    let any: &mut (dyn Any + Send) = &mut x;
    unsafe { *any.downcast_unchecked_mut::<u32>() ^= 1 };
    assert!(x != before);
}
