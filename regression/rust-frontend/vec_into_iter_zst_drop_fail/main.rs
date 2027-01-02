// Dropping the iterator drops the elements it still holds.
use std::sync::atomic::{AtomicU32, Ordering};

static DROPS: AtomicU32 = AtomicU32::new(0);

struct Unit;

impl Drop for Unit {
    fn drop(&mut self) {
        DROPS.fetch_add(1, Ordering::Relaxed);
    }
}

fn main() {
    let mut it = vec![Unit, Unit, Unit].into_iter();
    it.next();
    drop(it);
    assert!(DROPS.load(Ordering::Relaxed) == 1);
}
