use std::rc::Rc;

trait T {
    fn f(&self) -> u8;
}
struct S;
impl T for S {
    fn f(&self) -> u8 {
        1
    }
}

fn main() {
    let a: Rc<dyn T> = Rc::new(S);
    assert!(a.f() == 1);
}
