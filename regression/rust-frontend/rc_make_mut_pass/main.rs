use std::rc::Rc;

fn main() {
    let x = esbmc::any_u32();
    let mut a = Rc::new(x);
    *Rc::make_mut(&mut a) = x ^ 1;
    // Shared: the value is cloned first.
    let b = Rc::clone(&a);
    *Rc::make_mut(&mut a) = x ^ 2;
    assert!(*a == x ^ 2 && *b == x ^ 1);
    assert!(Rc::strong_count(&a) == 1 && Rc::strong_count(&b) == 1);
}
