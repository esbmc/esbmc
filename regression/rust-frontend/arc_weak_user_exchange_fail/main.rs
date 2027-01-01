use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

// A `compare_exchange_weak` of the crate may still fail spuriously beside
// those of `downgrade` and `upgrade`.
fn main() {
    let a = Arc::new(AtomicUsize::new(3));
    let b = Arc::downgrade(&a).upgrade().unwrap();
    let r = b.compare_exchange_weak(3, 4, Ordering::Acquire, Ordering::Relaxed);
    assert!(r.is_ok());
}
