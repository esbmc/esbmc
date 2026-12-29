use std::any::Any;

struct Metres(u16);

fn main() {
    let x = esbmc::any_u16();
    let value: Box<dyn Any> = if x == 41 { Box::new(x) } else { Box::new(Metres(x)) };
    assert!(value.downcast::<Metres>().is_ok());
}
