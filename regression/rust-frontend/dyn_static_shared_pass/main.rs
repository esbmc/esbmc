// A trait object of a static with interior mutability refers to that static: a
// write through either is seen through the other.
use std::sync::atomic::{AtomicU8, Ordering::SeqCst};

trait Counter: Sync {
    fn next(&self) -> u8;
}
impl Counter for AtomicU8 {
    fn next(&self) -> u8 {
        self.fetch_add(1, SeqCst)
    }
}

static COUNT: AtomicU8 = AtomicU8::new(1);
static COUNTERS: [&dyn Counter; 2] = [&COUNT, &COUNT];

fn main() {
    let x = esbmc::any_u8();
    assert!(COUNTERS[0].next() == 1);
    assert!(COUNTERS[1].next() == 2);
    COUNT.store(x, SeqCst);
    assert!(COUNTERS[0].next() == x);
    assert!(COUNT.load(SeqCst) == x.wrapping_add(1));
}
