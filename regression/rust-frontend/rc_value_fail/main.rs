use std::rc::Rc;

fn main() {
    let x = esbmc::any_u16();
    let a = Rc::new(x);
    let b = Rc::clone(&a);
    assert!(*b != x);
}
