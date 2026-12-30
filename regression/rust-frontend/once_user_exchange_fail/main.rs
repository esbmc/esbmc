use std::sync::atomic::{AtomicU32, Ordering::SeqCst};
use std::sync::Once;

fn main() {
    let once = Once::new();
    let word = AtomicU32::new(3);
    once.call_once(|| {
        assert!(word.compare_exchange_weak(3, 1, SeqCst, SeqCst).is_ok());
    });
}
