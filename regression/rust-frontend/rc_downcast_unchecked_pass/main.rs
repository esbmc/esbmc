// The counts and the allocation stay those of the `Rc<dyn Any>`.
#![feature(downcast_unchecked)]
use std::any::Any;
use std::rc::Rc;

#[repr(align(16))]
struct Wide(u16);
struct Feet(u16);

fn main() {
    let x = esbmc::any_u16();
    let any: Rc<dyn Any> = if x < 100 { Rc::new(Wide(x)) } else { Rc::new(Feet(x)) };
    if x >= 100 {
        let feet = unsafe { any.clone().downcast_unchecked::<Feet>() };
        assert!(feet.0 == x && Rc::strong_count(&feet) == 2);
    }
    assert!(Rc::strong_count(&any) == 1);
}
