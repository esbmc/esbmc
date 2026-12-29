use std::rc::Rc;

fn main() {
    let x = esbmc::any_u32();
    let a = Rc::new(x);
    let p = Rc::into_raw(a);
    let a = unsafe { Rc::from_raw(p) };
    assert!(*a != x);
}
