// As in `downcast_unchecked_uncoerced_pass`, through an upcast to `dyn Send`: no value
// is a `Node`, whose drop glue would drop a `dyn Send` in that of `dyn Send`.
#![feature(downcast_unchecked)]
use std::any::Any;

struct Node {
    _next: Option<Box<dyn Send>>,
}

fn main() {
    let x = esbmc::any_u8();
    let any: Box<dyn Any + Send> = if x > 5 { Box::new(x) } else { Box::new(x as i8) };
    if any.is::<Node>() {
        let _node = unsafe { any.downcast_unchecked::<Node>() };
    } else {
        let _sent: Box<dyn Send> = any;
    }
}
