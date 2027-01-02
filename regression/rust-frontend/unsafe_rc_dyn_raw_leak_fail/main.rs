use std::rc::Rc;

trait Value {
    fn get(&self) -> u64;
}
impl Value for u8 {
    fn get(&self) -> u64 {
        (*self).into()
    }
}
impl Value for u64 {
    fn get(&self) -> u64 {
        *self
    }
}

fn main() {
    let a: Rc<dyn Value> = Rc::new(3u8);
    unsafe { Rc::increment_strong_count(Rc::as_ptr(&a)) };
}
