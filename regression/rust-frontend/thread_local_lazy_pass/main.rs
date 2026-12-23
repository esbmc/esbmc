use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering};
static RUNS: AtomicU8 = AtomicU8::new(0);
fn first() -> Cell<u8> {
    RUNS.fetch_add(1, Ordering::Relaxed);
    Cell::new(5)
}
thread_local! {
    static A: Cell<u8> = first();
    static B: Cell<u8> = first();
}
fn main() {
    assert!(RUNS.load(Ordering::Relaxed) == 0);
    if esbmc::any_bool() {
        assert!(A.get() == 5);
        assert!(RUNS.load(Ordering::Relaxed) == 1);
    }
    A.set(6);
    let runs = RUNS.load(Ordering::Relaxed);
    assert!(A.get() == 6);
    assert!(runs == RUNS.load(Ordering::Relaxed));
    B.set(9);
    assert!(B.get() == 9);
    assert!(RUNS.load(Ordering::Relaxed) == runs);
}
