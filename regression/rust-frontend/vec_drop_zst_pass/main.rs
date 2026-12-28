use std::sync::atomic::{AtomicU32, Ordering};

static DROPS: AtomicU32 = AtomicU32::new(0);

struct Unit;

impl Drop for Unit {
    fn drop(&mut self) {
        DROPS.fetch_add(1, Ordering::Relaxed);
    }
}

fn main() {
    let mut v = Vec::new();
    v.push(Unit);
    v.push(Unit);
    drop(v);
    assert!(DROPS.load(Ordering::Relaxed) == 2);
}
