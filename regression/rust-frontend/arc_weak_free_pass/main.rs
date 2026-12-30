use std::sync::Arc;

fn main() {
    let a = Arc::new(Box::new(esbmc::any_u8()));
    let w = Arc::downgrade(&a);
    drop(a);
    assert!(w.upgrade().is_none());
}
