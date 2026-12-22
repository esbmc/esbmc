use std::rc::Rc;

trait T {
    fn f(self: Rc<Self>) -> usize;
}
struct S;
impl T for S {
    fn f(self: Rc<Self>) -> usize {
        Rc::strong_count(&self)
    }
}

fn main() {
    let a: Rc<dyn T> = Rc::new(S);
    assert!(a.f() == 1);
}
