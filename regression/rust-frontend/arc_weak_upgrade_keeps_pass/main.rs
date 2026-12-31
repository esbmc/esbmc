use std::sync::Arc;

fn main() {
    let x = esbmc::any_u8();
    let a = Arc::new(x);
    let w = Arc::downgrade(&a);
    let b = w.upgrade().unwrap();
    drop(a);
    assert!(*b == x);
    assert!(w.strong_count() == 1);
    drop(b);
    assert!(w.upgrade().is_none());
}
