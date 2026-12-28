use std::rc::Rc;

trait Super {
    fn f(&self) -> u8;
}
trait Sub: Super {
    fn g(&self) -> u8;
}
struct S(u8);
impl Super for S {
    fn f(&self) -> u8 {
        self.0
    }
}
impl Sub for S {
    fn g(&self) -> u8 {
        self.0 / 2
    }
}

fn main() {
    let x = esbmc::any_u8();
    let a: Rc<dyn Sub> = Rc::new(S(x));
    let b: Rc<dyn Super> = a.clone();
    assert!(a.g() == x / 2 && Rc::strong_count(&b) == 2);
    assert!(b.f() == a.g());
}
