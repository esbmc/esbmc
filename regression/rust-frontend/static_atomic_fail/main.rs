use std::sync::atomic::{AtomicU8, Ordering};

static COUNT: AtomicU8 = AtomicU8::new(0);

fn main() {
    COUNT.fetch_add(1, Ordering::SeqCst);
    COUNT.fetch_add(1, Ordering::SeqCst);
    assert!(COUNT.load(Ordering::SeqCst) == 1);
}
