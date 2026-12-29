// `Rc<dyn Any>::downcast` keeps the allocation and its counts, and `dyn Any`
// is reached from a trait that has it as supertrait.
use std::{any::Any, rc::Rc};

trait Length: Any {
    fn metres(&self) -> u16;
}
struct Metres(u16);
struct Feet(u16);
impl Length for Metres {
    fn metres(&self) -> u16 {
        self.0
    }
}
impl Length for Feet {
    fn metres(&self) -> u16 {
        self.0 / 3
    }
}

fn main() {
    let x = esbmc::any_u16();
    let length: Rc<dyn Length> = if x < 100 { Rc::new(Metres(x)) } else { Rc::new(Feet(x)) };
    let any: Rc<dyn Any> = length.clone();
    match any.downcast::<Metres>() {
        Ok(m) => assert!(m.0 == x && x < 100 && Rc::strong_count(&m) == 2),
        Err(any) => assert!(any.is::<Feet>() && x >= 100),
    }
    assert!(length.metres() <= x);
    assert!(Rc::strong_count(&length) == 1);
}
