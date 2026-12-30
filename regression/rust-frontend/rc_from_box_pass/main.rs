use std::rc::Rc;

fn main() {
    let x = esbmc::any_u32();
    let a: Rc<u32> = Rc::from(Box::new(x));
    let b = Rc::clone(&a);
    assert!(*b == x && Rc::strong_count(&a) == 2);
    // The value moves: its own allocation is freed once.
    let c: Rc<Box<u8>> = Rc::from(Box::new(Box::new(5)));
    assert!(**c == 5);
}
