#![feature(downcast_unchecked)]
use std::any::Any;

fn main() {
    let any: Box<dyn Any> = Box::new(esbmc::any_u32());
    let b = unsafe { any.downcast_unchecked::<u32>() };
    assert!(*b != 7);
}
