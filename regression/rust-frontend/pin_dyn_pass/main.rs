use std::pin::Pin;
use std::rc::Rc;

trait Value {
    fn get(&self) -> u8;
}
struct S(u8);
impl Value for S {
    fn get(&self) -> u8 {
        self.0
    }
}

fn main() {
    let x = esbmc::any_u8();
    let a: Pin<Box<dyn Value>> = Box::pin(S(x));
    let b: Pin<Rc<dyn Value>> = Rc::pin(S(x / 2));
    assert!(a.get() / 2 == b.get());
}
