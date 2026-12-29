use std::{any::Any, rc::Rc};

struct Metres(u16);
struct Feet(u16);

fn main() {
    let x = esbmc::any_u16();
    let any: Rc<dyn Any> = if x == 300 { Rc::new(Metres(x)) } else { Rc::new(Feet(x)) };
    if let Ok(metres) = any.downcast::<Metres>() {
        assert!(metres.0 != 300);
    }
}
