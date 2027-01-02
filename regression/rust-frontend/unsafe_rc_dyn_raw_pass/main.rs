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
impl Value for () {
    fn get(&self) -> u64 {
        0
    }
}

fn main() {
    let x = esbmc::any_u64();
    let a: Rc<dyn Value> = match esbmc::any_u8() {
        0 => Rc::new(x as u8),
        1 => Rc::new(x),
        _ => Rc::new(()),
    };
    let y = a.get();
    let p = Rc::into_raw(a);
    let a = unsafe {
        Rc::increment_strong_count(p);
        Rc::from_raw(p)
    };
    assert!(Rc::strong_count(&a) == 2);
    assert!(a.get() == y && (y == x || y == x % 256 || y == 0));
    unsafe { Rc::decrement_strong_count(p) };
    assert!(Rc::strong_count(&a) == 1);
}
