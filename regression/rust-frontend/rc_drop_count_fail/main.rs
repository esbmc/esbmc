use std::rc::Rc;

fn main() {
    let a = Rc::new(esbmc::any_u32());
    let b = Rc::clone(&a);
    drop(b);
    assert!(Rc::strong_count(&a) == 2);
}
