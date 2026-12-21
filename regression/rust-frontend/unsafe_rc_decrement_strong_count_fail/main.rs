use std::rc::Rc;

fn main() {
    let a = Rc::new(esbmc::any_u8());
    let p = Rc::as_ptr(&a);
    unsafe { Rc::increment_strong_count(p) };
    unsafe { Rc::increment_strong_count(p) };
    unsafe { Rc::decrement_strong_count(p) };
    assert!(Rc::strong_count(&a) == 1);
}
