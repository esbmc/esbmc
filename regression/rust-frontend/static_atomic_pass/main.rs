use std::sync::atomic::{AtomicU8, Ordering};

static COUNT: AtomicU8 = AtomicU8::new(0);
static R: &AtomicU8 = &COUNT;

fn main() {
    COUNT.fetch_add(1, Ordering::SeqCst);
    R.fetch_add(2, Ordering::SeqCst);
    assert!(COUNT.load(Ordering::SeqCst) == 3);
    let x = esbmc::any_u8();
    COUNT.store(x, Ordering::SeqCst);
    assert!(R.load(Ordering::SeqCst) == x);
}
