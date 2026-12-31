// Its case would drop a `dyn Any` within the drop glue of `dyn Any`, which symex
// unwinds without a bound.
#![feature(downcast_unchecked)]
use std::any::Any;

fn main() {
    let any: Box<dyn Any> = Box::new(esbmc::any_u8());
    if any.is::<u16>() {
        let _never = unsafe { any.downcast_unchecked::<Box<dyn Any>>() };
    }
}
