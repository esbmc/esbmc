use std::sync::{Arc, Weak};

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
    let a: Arc<dyn Value> = if x > 9 { Arc::new(x) } else { Arc::new(7u8) };
    let y = a.get();
    let w = unsafe { Weak::from_raw(Arc::downgrade(&a).into_raw()) };
    assert!(Arc::strong_count(&a) == 1 && Arc::weak_count(&a) == 1);
    assert!(w.upgrade().is_some_and(|b| b.get() == y));
    drop(a);
    assert!(w.upgrade().is_none());
}
