use std::sync::atomic::{AtomicU32, Ordering};

// compare_exchange_weak may fail even when the value matches.
fn main() {
    let a = AtomicU32::new(3);
    assert!(a.compare_exchange_weak(3, 4, Ordering::SeqCst, Ordering::Relaxed).is_ok());
}
