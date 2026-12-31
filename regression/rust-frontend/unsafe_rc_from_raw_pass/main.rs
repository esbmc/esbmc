use std::rc::Rc;

fn main() {
    let x = esbmc::any_u32();
    let a = Rc::new(x);
    let b = Rc::clone(&a);
    let p = Rc::into_raw(a);
    let a = unsafe { Rc::from_raw(p) };
    assert!(*a == x && Rc::ptr_eq(&a, &b));
    assert!(Rc::strong_count(&a) == 2);
}
