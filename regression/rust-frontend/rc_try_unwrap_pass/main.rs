use std::rc::Rc;

fn main() {
    let x = esbmc::any_u8();
    let a = Rc::new(x);
    assert!(Rc::try_unwrap(a).unwrap() == x);
    let mut b = Rc::new(x);
    let c = Rc::clone(&b);
    assert!(Rc::get_mut(&mut b).is_none());
    drop(c);
    *Rc::get_mut(&mut b).unwrap() = 9;
    assert!(*b == 9);
}
