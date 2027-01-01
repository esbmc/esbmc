// For 100 the value is a `Feet`, which has the layout of `Metres`.
#![feature(downcast_unchecked)]
use std::any::Any;

struct Metres(u16);
struct Feet(u16);

fn main() {
    let x = esbmc::any_u16();
    let (m, f) = (Metres(x), Feet(x));
    let any: &dyn Any = if x < 100 { &m } else { &f };
    if x <= 100 {
        assert!(unsafe { any.downcast_unchecked_ref::<Metres>() }.0 == x);
    }
}
