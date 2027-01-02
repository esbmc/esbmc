// The `Weak` keeps the allocation, but no Arc is left.
use std::sync::Arc;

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
    let a: Arc<dyn Value> = Arc::new(3u8);
    let w = Arc::downgrade(&a);
    let p = Arc::into_raw(a);
    unsafe {
        Arc::decrement_strong_count(p);
        Arc::increment_strong_count(p);
    }
    assert!(w.upgrade().is_some());
}
