use std::sync::Arc;

fn empty() -> Arc<[u32]> {
    Arc::default()
}

fn main() {
    let mut a = empty();
    assert!(a.is_empty() && Arc::strong_count(&a) == 2);
    assert!(Arc::get_mut(&mut a).is_none());
    let b = empty();
    assert!(Arc::ptr_eq(&a, &b) && Arc::strong_count(&a) == 3);
    let w = Arc::downgrade(&b);
    drop(b);
    drop(a);
    let c = w.upgrade().unwrap();
    assert!(Arc::strong_count(&c) == 2 && Arc::weak_count(&c) == 1);
}
