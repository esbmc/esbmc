use std::cell::Cell;
use std::rc::Rc;

fn main() {
    let x = esbmc::any_u8();
    let a = Rc::new(Cell::new(0u8));
    let b = Rc::clone(&a);
    b.set(x);
    assert!(a.get() == 0);
}
