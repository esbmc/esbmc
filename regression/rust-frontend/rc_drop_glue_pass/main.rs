use std::rc::Rc;

fn main() {
    let x = esbmc::any_u8();
    let a = Rc::new(Box::new(x));
    let b = Rc::clone(&a);
    assert!(**b == x);
    drop(a);
    assert!(Rc::strong_count(&b) == 1);
}
