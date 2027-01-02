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
impl Value for u128 {
    fn get(&self) -> u64 {
        *self as u64
    }
}

fn main() {
    let x = esbmc::any_u64();
    let a: Rc<dyn Value> = if x > 9 { Rc::new(x) } else { Rc::new(7u128) };
    let y = a.get();
    let a = unsafe { Rc::from_raw(Rc::into_raw(a)) };
    assert!(a.get() == y && (y == x || y == 7));
}
