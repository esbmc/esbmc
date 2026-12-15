use std::sync::atomic::{AtomicU8, Ordering};

static COUNT: AtomicU8 = AtomicU8::new(0);
static R: &AtomicU8 = &COUNT;

fn main() {
    R.fetch_add(1, Ordering::SeqCst);
    assert!(COUNT.load(Ordering::SeqCst) == 1);
}
