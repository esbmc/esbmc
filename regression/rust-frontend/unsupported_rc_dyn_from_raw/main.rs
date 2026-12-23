use std::rc::Rc;

trait Value {
    fn get(&self) -> u8;
}
impl Value for u8 {
    fn get(&self) -> u8 {
        *self
    }
}

fn main() {
    let a: Rc<dyn Value> = Rc::new(3u8);
    let b = unsafe { Rc::from_raw(Rc::into_raw(a)) };
    assert!(b.get() == 3);
}
