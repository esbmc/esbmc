use std::cell::{Ref, RefCell};

trait Value {
    fn get(&self) -> u8;
}
impl Value for u8 {
    fn get(&self) -> u8 {
        *self
    }
}

fn main() {
    let c = RefCell::new(3u8);
    let r: Ref<'_, dyn Value> = c.borrow();
    assert!(r.get() == 3);
}
