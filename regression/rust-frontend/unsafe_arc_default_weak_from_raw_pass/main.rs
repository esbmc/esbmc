use std::sync::{Arc, Weak};

fn main() {
    let a: Arc<[u32]> = Arc::default();
    let a: Arc<[u32; 0]> = a.try_into().unwrap();
    let p = Weak::into_raw(Arc::downgrade(&a));
    let w = unsafe { Weak::from_raw(p) };
    assert!(Arc::weak_count(&a) == 1);
    drop(a);
    // alloc keeps a count of its own.
    assert!(w.upgrade().is_some());
}
