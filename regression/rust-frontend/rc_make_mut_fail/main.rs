use std::rc::Rc;

fn main() {
    let mut a = Rc::new(1u8);
    let b = Rc::clone(&a);
    *Rc::make_mut(&mut a) = 2;
    assert!(*b == 2);
}
