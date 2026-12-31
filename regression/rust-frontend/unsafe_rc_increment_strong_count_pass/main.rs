use std::rc::Rc;

fn main() {
    let x = esbmc::any_u8();
    let a = Rc::new(x);
    let p = Rc::as_ptr(&a);
    unsafe { Rc::increment_strong_count(p) };
    assert!(Rc::strong_count(&a) == 2);
    unsafe { Rc::decrement_strong_count(p) };
    assert!(Rc::strong_count(&a) == 1 && *a == x);
}
