// `Box<dyn Any>::downcast` returns the box, or gives it back when its type is
// another; either way it is freed once.
use std::any::Any;

struct Metres(u16);

fn make(x: u16) -> Box<dyn Any> {
    if x < 100 {
        Box::new(Metres(x))
    } else {
        Box::new(x)
    }
}

fn main() {
    let x = esbmc::any_u16();
    match make(x).downcast::<Metres>() {
        Ok(m) => assert!(m.0 == x && x < 100),
        Err(other) => assert!(*other.downcast::<u16>().unwrap() == x && x >= 100),
    }
    let sent: Box<dyn Any + Send> = Box::new(Metres(x));
    assert!(sent.downcast::<Metres>().is_ok_and(|m| m.0 == x));
}
