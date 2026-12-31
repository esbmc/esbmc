use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

static N: AtomicU32 = AtomicU32::new(0);

#[unsafe(no_mangle)]
extern "C" fn __gmon_start__() {
    N.store(1, Relaxed);
}

// Fails natively on Linux: the start-up code calls `__gmon_start__`.
fn main() {
    assert!(N.load(Relaxed) == 0);
}
