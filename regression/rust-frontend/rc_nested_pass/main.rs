use std::rc::Rc;

fn main() {
    let x = esbmc::any_u8();
    let a = Rc::new(Rc::new(x));
    let b = Rc::clone(&a);
    assert!(Rc::strong_count(&a) == 2);
    assert!(Rc::strong_count(&*a) == 1);
    assert!(**b == x);
}
