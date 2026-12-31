use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Once;

static INIT: Once = Once::new();
static CALLS: AtomicU8 = AtomicU8::new(0);

fn setup() {
    INIT.call_once(|| {
        CALLS.fetch_add(1, Ordering::SeqCst);
    });
}

fn main() {
    setup();
    setup();
    assert!(CALLS.load(Ordering::SeqCst) == 1);
}
