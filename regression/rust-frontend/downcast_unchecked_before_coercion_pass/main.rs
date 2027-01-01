// The driver lowers `make`, which coerces to `dyn Any`, after `main`, which names a
// type to compare with. A dropped `Metres` frees its box.
#![feature(downcast_unchecked)]
use std::any::Any;

struct Metres(Box<u16>);
struct Feet(Box<u16>);

fn main() {
    let x = esbmc::any_u16();
    drop(make(x));
    let any = make(x);
    assert!(any.is::<Metres>());
    assert!(*unsafe { any.downcast_unchecked::<Metres>() }.0 == x);
}

fn make(x: u16) -> Box<dyn Any + Send> {
    Box::new(Metres(Box::new(x)))
}
