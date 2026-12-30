use std::rc::Rc;

fn main() {
    let a: Rc<u32> = Rc::from(Box::new(esbmc::any_u32()));
    assert!(*a != 7);
}
