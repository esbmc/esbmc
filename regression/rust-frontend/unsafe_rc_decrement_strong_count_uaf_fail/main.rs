use std::rc::Rc;

fn main() {
    let x = esbmc::any_u8();
    let a = Rc::new(x);
    let p = Rc::into_raw(a);
    unsafe { Rc::decrement_strong_count(p) };
    let a = unsafe { Rc::from_raw(p) };
    assert!(*a == x);
}
