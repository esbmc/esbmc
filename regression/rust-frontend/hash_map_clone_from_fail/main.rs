use std::cell::Cell;
use std::collections::HashMap;
use std::rc::Rc;

thread_local!(static SEEN: Cell<usize> = const { Cell::new(0) });

#[derive(Clone)]
struct D(Rc<u8>);
impl Drop for D {
    fn drop(&mut self) {
        SEEN.set(Rc::strong_count(&self.0));
    }
}

fn main() {
    let r = Rc::new(1u8);
    let mut a = HashMap::from([(1u8, D(Rc::clone(&r)))]);
    let b = HashMap::from([(1u8, D(Rc::clone(&r)))]);
    a.clone_from(&b);
    assert!(SEEN.get() == 4);
}
