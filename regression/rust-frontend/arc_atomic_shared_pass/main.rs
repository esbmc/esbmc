use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

fn main() {
    let x = esbmc::any_u8();
    let a = Arc::new(AtomicU8::new(x));
    let b = Arc::clone(&a);
    b.fetch_add(1, Ordering::SeqCst);
    assert!(a.load(Ordering::SeqCst) == x.wrapping_add(1));
    assert!(Arc::strong_count(&a) == 2);
}
