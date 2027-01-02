use std::sync::Weak;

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
    let w: Weak<dyn Value> = Weak::<u64>::new();
    let w = unsafe { Weak::from_raw(w.into_raw()) };
    assert!(w.upgrade().is_none());
}
