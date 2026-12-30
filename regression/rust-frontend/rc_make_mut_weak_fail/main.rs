use std::rc::Rc;

fn main() {
    let mut a = Rc::new(esbmc::any_u32());
    let weak = Rc::downgrade(&a);
    *Rc::make_mut(&mut a) = 1;
    assert!(weak.upgrade().is_some());
}
