use std::sync::{Arc, Weak};

fn main() {
    let x = esbmc::any_u16();
    let a: Arc<[u16]> = Arc::from(vec![x, 1, 2]);
    let p = Arc::into_raw(a);
    let a = unsafe {
        Arc::increment_strong_count(p);
        Arc::from_raw(p)
    };
    assert!(Arc::strong_count(&a) == 2 && a.len() == 3 && a[0] == x);
    unsafe { Arc::decrement_strong_count(p) };
    let w = unsafe { Weak::from_raw(Weak::into_raw(Arc::downgrade(&a))) };
    assert!(Arc::strong_count(&a) == 1 && Arc::weak_count(&a) == 1);
    drop(a);
    assert!(w.upgrade().is_none());

    let s: Arc<str> = Arc::from("abc");
    let s = unsafe { Arc::from_raw(Arc::into_raw(s)) };
    assert!(&*s == "abc" && Arc::strong_count(&s) == 1);
    let empty: Arc<[u16]> = Arc::from([]);
    let empty = unsafe { Arc::from_raw(Arc::into_raw(empty)) };
    assert!(empty.is_empty());
}
