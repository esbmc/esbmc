// A `dyn Any` from an upcast names the type of the value, whose tag differs from
// that behind the subtrait.
#![feature(downcast_unchecked)]
use std::any::Any;

struct Metres(u16);
struct Feet(u16);

trait Length: Any {}
impl Length for Feet {}
impl Length for Metres {}

fn main() {
    let x = esbmc::any_u16();
    let (m, f) = (Metres(x), Feet(x));
    let first: &dyn Any = &m;
    assert!(first.is::<Metres>());
    let length: &dyn Length = &f;
    let any: &dyn Any = length;
    assert!(unsafe { any.downcast_unchecked_ref::<Metres>() }.0 == x);
}
