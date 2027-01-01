// No value is a `Node`, so its tag is one that no `dyn Any` has.
#![feature(downcast_unchecked)]
use std::any::Any;

struct Node {
    _next: Option<Box<dyn Any>>,
}

fn main() {
    let x = esbmc::any_u8();
    let any: Box<dyn Any> = if x > 5 { Box::new(x) } else { Box::new(x as i8) };
    if x == 5 {
        let _node = unsafe { any.downcast_unchecked::<Node>() };
    }
}
