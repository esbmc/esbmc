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
    let x = esbmc::any_u64();
    let a: Rc<dyn Value> = if x > 255 { Rc::new(x) } else { Rc::new(x as u8) };
    let a = unsafe { Rc::from_raw(Rc::into_raw(a)) };
    assert!(a.get() != 300);
}
