use std::sync::Arc;

fn main() {
    let a = Arc::new(esbmc::any_u8());
    let w = Arc::downgrade(&a);
    let b = w.upgrade();
    assert!(b.is_some());
    assert!(Arc::strong_count(&a) == 1);
}
