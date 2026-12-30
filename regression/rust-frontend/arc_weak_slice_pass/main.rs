use std::sync::{Arc, Weak};

fn main() {
    let x = esbmc::any_u8();
    let a: Arc<[u8]> = Arc::new([1, x, 3]);
    let w: Weak<[u8]> = Arc::downgrade(&a);
    let b = w.upgrade().unwrap();
    assert!(b.len() == 3 && b[1] == x);
    drop(a);
    drop(b);
    assert!(w.upgrade().is_none());
}
