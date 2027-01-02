// The `Weak` keeps the allocation, but no Arc is left.
use std::sync::Arc;

fn main() {
    let a: Arc<[u8]> = Arc::from([1, 2].as_slice());
    let w = Arc::downgrade(&a);
    let p = Arc::into_raw(a);
    unsafe {
        Arc::decrement_strong_count(p);
        Arc::increment_strong_count(p);
    }
    assert!(w.upgrade().is_some());
}
