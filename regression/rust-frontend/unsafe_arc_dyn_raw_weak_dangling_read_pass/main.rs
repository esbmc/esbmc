// Reading the pointer from memory checks its vtable.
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
    let p = w.into_raw();
    let w = unsafe { Weak::from_raw((&raw const p).read()) };
    assert!(w.upgrade().is_none());
}
