use std::sync::{Arc, Weak};

fn main() {
    let x = esbmc::any_u8();
    let empty: Weak<u8> = Weak::new();
    assert!(empty.upgrade().is_none() && empty.strong_count() == 0);
    let a = Arc::new(x);
    let w = Arc::downgrade(&a);
    assert!(*w.upgrade().unwrap() == x);
    assert!(Arc::strong_count(&a) == 1 && Arc::weak_count(&a) == 1);
    let second = w.clone();
    assert!(w.ptr_eq(&second) && Arc::weak_count(&a) == 2);
    drop(w);
    drop(a);
    assert!(second.upgrade().is_none());
}
