use std::rc::Rc;

fn main() {
    let a = Rc::new(esbmc::any_u8());
    let _b = Rc::clone(&a);
    assert!(Rc::strong_count(&a) == 1);
}
