use std::cell::RefCell;
use std::rc::Rc;

trait Flag {
    fn get(&self) -> Option<bool>;
}
impl Flag for Option<bool> {
    fn get(&self) -> Option<bool> {
        *self
    }
}

fn main() {
    let b = esbmc::any_bool();
    let flag: Rc<RefCell<dyn Flag>> = Rc::new(RefCell::new(Some(b)));
    let other = Rc::clone(&flag);
    drop(flag);
    assert!(other.borrow().get() == Some(b));
}
